//! GripForge (player/vendor, not in wgpu 30.0.1): a render pipeline the browser builds on its own threads.
//!
//! wgpu calls `GPUDevice.createRenderPipeline`, which hands an object back at once but leaves the browser to compile
//! it before the first command that uses it: the frame that first draws a kind of mesh waits for that compile (100 to
//! 450 ms in the first seconds of a room). `createRenderPipelineAsync` is the browser's own way to build it on its
//! threads and say when it is done: the pipeline is asked that way, and the pipeline cache of the engine (Bevy's
//! `PipelineCache`, through `crate::gripforge_pending`) draws with it only once the promise is resolved.
//!
//! Someone who must have it before (a pass recorded with it, `get_bind_group_layout`) gets it made the usual way at
//! that moment, from the same descriptor: as before, nothing is lost. A rejected promise (a pipeline the browser
//! refuses) is made the usual way too, so the error is told as wgpu tells it.
use alloc::rc::{Rc, Weak};
use core::cell::{OnceCell, RefCell};

use super::webgpu_sys;

#[derive(Debug)]
struct Slot {
    pipeline: OnceCell<webgpu_sys::GpuRenderPipeline>,
    /// What makes it the usual way, kept until it is made.
    make: RefCell<Option<(webgpu_sys::GpuDevice, webgpu_sys::GpuRenderPipelineDescriptor)>>,
}

impl Slot {
    fn get(&self) -> &webgpu_sys::GpuRenderPipeline {
        self.pipeline.get_or_init(|| {
            let (device, desc) = self
                .make
                .borrow_mut()
                .take()
                .expect("a render pipeline neither made nor makeable");
            device.create_render_pipeline(&desc).unwrap()
        })
    }
}

/// A render pipeline asked with `createRenderPipelineAsync` (see the module).
#[derive(Debug, Clone)]
pub struct AsyncRenderPipeline(Rc<Slot>);

impl AsyncRenderPipeline {
    /// Asks the browser to build it on its threads; never waits.
    pub(crate) fn start(device: &webgpu_sys::GpuDevice, desc: webgpu_sys::GpuRenderPipelineDescriptor) -> Self {
        let promise = device.create_render_pipeline_async(&desc);
        let slot = Rc::new(Slot {
            pipeline: OnceCell::new(),
            make: RefCell::new(Some((device.clone(), desc))),
        });
        let weak: Weak<Slot> = Rc::downgrade(&slot);
        wasm_bindgen_futures::spawn_local(async move {
            let made = wasm_bindgen_futures::JsFuture::from(promise).await;
            let Some(slot) = weak.upgrade() else {
                return;
            };
            match made {
                Ok(pipeline) => {
                    // Made the usual way meanwhile (someone needed it): that one stays.
                    let _ = slot.pipeline.set(pipeline);
                    slot.make.borrow_mut().take();
                }
                Err(err) => {
                    log::warn!("createRenderPipelineAsync refused ({err:?}): made the usual way");
                    slot.get();
                }
            }
        });
        Self(slot)
    }

    /// Whether the browser finished it (never waits).
    pub fn ready(&self) -> bool {
        self.0.pipeline.get().is_some()
    }

    /// The pipeline; made the usual way now if the browser did not finish it yet.
    pub(crate) fn get(&self) -> &webgpu_sys::GpuRenderPipeline {
        self.0.get()
    }
}

#[cfg(send_sync)]
unsafe impl Send for AsyncRenderPipeline {}
#[cfg(send_sync)]
unsafe impl Sync for AsyncRenderPipeline {}

/// The render pipeline `pipeline` waits for, if the browser still builds it (`crate::gripforge_pending`).
pub(crate) fn pending_of(pipeline: &crate::RenderPipeline) -> Option<AsyncRenderPipeline> {
    let web = &pipeline.inner.as_webgpu_opt()?.inner;
    (!web.ready()).then(|| web.clone())
}
