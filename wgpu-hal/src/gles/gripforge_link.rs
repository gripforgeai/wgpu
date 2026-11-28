//! GripForge (player/vendor/README-gripforge.md, written here, not in wgpu-hal 30.0.1): a GL program linked in two
//! halves when the browser compiles on its own threads (`KHR_parallel_shader_compile`).
//!
//! wgpu-hal makes a render pipeline in one go: it compiles the shaders, links the program, then asks the link status
//! and the uniform locations at once. On WebGL2 each of those questions waits for the driver: 50 to 450 ms on the
//! thread of the page per pipeline, the first time a kind of mesh is drawn. With the extension, compiling and linking
//! only start the work; asking `COMPLETION_STATUS_KHR` never waits. So the program is started at creation, and what is
//! read from the linked program (the link status, the bindings of the blocks and textures, the uniform locations) is
//! read once the browser says the link is over ([`Linked::ready`]), or when the pipeline is first recorded, whichever
//! comes first (the second waits, as before).
//!
//! The pipeline cache of the engine (Bevy's `PipelineCache`) takes the pipeline it just made with
//! [`take_pending_program`] and asks [`PendingProgram::ready`] each frame: it draws with it only once it is ready, so
//! no frame waits for a link. Without the extension (native GL, a browser without it) the program is finished at
//! creation, as wgpu-hal does: the same functions, nothing pending.
use alloc::{string::String, sync::Arc, sync::Weak, vec::Vec};
use core::cell::RefCell;
use std::sync::OnceLock;

use arrayvec::ArrayVec;
use glow::HasContext;
use naga::FastHashMap;
use parking_lot::Mutex;

/// What the second half reads (wgpu-hal's fields of `PipelineInner`, now filled once the link is over).
#[derive(Debug, Default)]
pub(super) struct LinkedState {
    pub(super) first_instance_location: Option<glow::UniformLocation>,
    pub(super) immediates_descs: ArrayVec<super::ImmediateDesc, { super::MAX_IMMEDIATES_COMMANDS }>,
}

/// What the second half needs from the first (the reflection of the shaders, read when they were translated).
pub(super) struct Deferred {
    pub(super) name_binding_map: FastHashMap<String, (super::BindingRegister, u8)>,
    pub(super) immediates_items:
        ArrayVec<Vec<naga::back::glsl::ImmediateItem>, { crate::MAX_CONCURRENT_SHADER_STAGES }>,
    pub(super) has_stages: wgt::ShaderStages,
    pub(super) private_caps: super::PrivateCapabilities,
    /// The context to read the program with (weak: the adapter keeps the programs).
    pub(super) shared: Weak<super::AdapterShared>,
}

/// The second half of a program, done once.
#[derive(Default)]
pub(super) struct Linked {
    state: OnceLock<LinkedState>,
    deferred: Mutex<Option<Deferred>>,
}

impl core::fmt::Debug for Linked {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Linked")
            .field("done", &self.state.get().is_some())
            .finish()
    }
}

impl Linked {
    /// A program whose second half waits for the browser.
    pub(super) fn pending(deferred: Deferred) -> Self {
        Self {
            state: OnceLock::new(),
            deferred: Mutex::new(Some(deferred)),
        }
    }

    /// A program read already (`finish` done at creation).
    pub(super) fn done(state: LinkedState) -> Self {
        let linked = Self::default();
        let _ = linked.state.set(state);
        linked
    }

    /// What the linked program says; waits for the link if it is not over (a pipeline recorded before it was ready).
    pub(super) fn get(&self, program: glow::Program) -> &LinkedState {
        self.state.get_or_init(|| {
            let Some(deferred) = self.deferred.lock().take() else {
                return LinkedState::default();
            };
            let Some(shared) = deferred.shared.upgrade() else {
                return LinkedState::default();
            };
            let gl = &shared.context.lock();
            // A link that failed is told here, the pipeline being made already: it draws nothing.
            finish(gl, program, deferred).unwrap_or_else(|err| {
                log::error!("GL program link failed: {err:?}");
                LinkedState::default()
            })
        })
    }

    /// Whether the browser finished the link (never waits), its second half read then.
    pub(super) fn ready(&self, program: glow::Program) -> bool {
        if self.state.get().is_some() {
            return true;
        }
        let shared = match self.deferred.lock().as_ref() {
            Some(d) => d.shared.upgrade(),
            None => None,
        };
        if let Some(shared) = shared {
            let gl = &shared.context.lock();
            if !unsafe { gl.get_program_completion_status(program) } {
                return false;
            }
        }
        self.get(program);
        true
    }
}

/// The second half: the link status, then what wgpu-hal reads from the linked program (unchanged from wgpu-hal's
/// `create_program`).
pub(super) fn finish(
    gl: &glow::Context,
    program: glow::Program,
    deferred: Deferred,
) -> Result<LinkedState, crate::PipelineError> {
    let Deferred {
        name_binding_map,
        immediates_items,
        has_stages,
        private_caps,
        ..
    } = deferred;
    let linked_ok = unsafe { gl.get_program_link_status(program) };
    let msg = unsafe { gl.get_program_info_log(program) };
    if !linked_ok {
        return Err(crate::PipelineError::Linkage(has_stages, msg));
    }
    if !msg.is_empty() {
        log::debug!("\tLink message: {msg}");
    }

    if !private_caps.contains(super::PrivateCapabilities::SHADER_BINDING_LAYOUT) {
        // This remapping is only needed if we aren't able to put the binding layout
        // in the shader. We can't remap storage buffers this way.
        unsafe { gl.use_program(Some(program)) };
        for (ref name, (register, slot)) in name_binding_map {
            log::trace!("Get binding {name:?} from program {program:?}");
            match register {
                super::BindingRegister::UniformBuffers => {
                    let index = unsafe { gl.get_uniform_block_index(program, name) }.unwrap();
                    log::trace!("\tBinding slot {slot} to block index {index}");
                    unsafe { gl.uniform_block_binding(program, index, slot as _) };
                }
                super::BindingRegister::StorageBuffers => {
                    let index = unsafe { gl.get_shader_storage_block_index(program, name) }.unwrap();
                    log::error!("Unable to re-map shader storage block {name} to {index}");
                    return Err(crate::DeviceError::Lost.into());
                }
                super::BindingRegister::Textures | super::BindingRegister::Images => {
                    let location = unsafe { gl.get_uniform_location(program, name) };
                    unsafe { gl.uniform_1_i32(location.as_ref(), slot as _) };
                }
            }
        }
    }

    let mut uniforms = ArrayVec::new();

    for stage_items in immediates_items {
        for item in stage_items {
            let location = unsafe { gl.get_uniform_location(program, &item.access_path) };

            log::trace!(
                "immediate data item: name={}, ty={:?}, offset={}, location={:?}",
                item.access_path,
                item.ty,
                item.offset,
                location,
            );

            if let Some(location) = location {
                uniforms.push(super::ImmediateDesc {
                    location,
                    offset: item.offset,
                    size_bytes: item.size_bytes,
                    ty: item.ty,
                });
            }
        }
    }

    let first_instance_location = if has_stages.contains(wgt::ShaderStages::VERTEX) {
        // If this returns none (the uniform isn't active), that's fine, we just won't set it.
        unsafe { gl.get_uniform_location(program, naga::back::glsl::FIRST_INSTANCE_BINDING) }
    } else {
        None
    };

    Ok(LinkedState {
        first_instance_location,
        immediates_descs: uniforms,
    })
}

std::thread_local! {
    /// The program of the last render or compute pipeline this thread made, while its link is not over.
    static LAST: RefCell<Option<Arc<super::PipelineInner>>> = const { RefCell::new(None) };
}

/// Noted by `create_pipeline` for the one who made the pipeline (`take_pending_program`); `None` when it is ready.
pub(super) fn note_last(inner: Option<&Arc<super::PipelineInner>>) {
    let pending = inner.filter(|i| i.linked.state.get().is_none()).cloned();
    LAST.with(|l| *l.borrow_mut() = pending);
}

/// The GL program of a pipeline the browser still links (see the module).
#[derive(Debug, Clone)]
pub struct PendingProgram(Arc<super::PipelineInner>);

impl PendingProgram {
    /// Whether the link is over (never waits). Once it says `true`, the pipeline draws without waiting.
    pub fn ready(&self) -> bool {
        self.0.linked.ready(self.0.program)
    }

    /// Waits for the link and reads the program (a pipeline someone must have now).
    pub fn finish(&self) {
        self.0.linked.get(self.0.program);
    }
}

#[cfg(send_sync)]
unsafe impl Send for PendingProgram {}
#[cfg(send_sync)]
unsafe impl Sync for PendingProgram {}

/// The program of the pipeline this thread made last, if the browser still links it; taken (the next call answers
/// `None` until another pipeline is made). Call it right after `create_render_pipeline` on the same thread.
pub fn take_pending_program() -> Option<PendingProgram> {
    LAST.with(|l| l.borrow_mut().take()).map(PendingProgram)
}
