//! GripForge (not in wgpu 30.0.1): a render or compute pipeline the browser builds on its own threads.
//!
//! wgpu calls `GPUDevice.createRenderPipeline` / `createComputePipeline`, which hand an object back at once but leave
//! the browser to compile it before the first command that uses it: Chrome's GPU process compiles it right there, and
//! every frame in flight waits for it (1.8 to 2.3 s in the first seconds of a room, #2183). `createRenderPipelineAsync`
//! / `createComputePipelineAsync` are the browser's own way to build it on its threads and say when it is done: the
//! pipeline is asked that way, and the pipeline cache of the engine (Bevy's `PipelineCache`, through
//! `crate::gripforge_pending`) uses it only once the promise is resolved.
//!
//! wgpu's contract stays: a pipeline is usable as soon as `create_*_pipeline` returns. Someone who uses it before the
//! browser finished (a pass recorded with it, `get_bind_group_layout`) gets it made by the synchronous call at that
//! moment, from the same descriptor, which is what wgpu does without this file. A rejected promise (a pipeline the
//! browser refuses) is made by the synchronous call too: that call is the one that reports the validation error to the
//! device's error scopes and uncaptured-error handler, as wgpu does.
use alloc::rc::{Rc, Weak};
use core::cell::{OnceCell, RefCell};

use super::webgpu_sys;

/// What differs between a render and a compute pipeline: the descriptor, the object, the two ways to make it.
pub(crate) trait Kind: 'static {
    type Desc: 'static + core::fmt::Debug;
    type Pipeline: 'static + core::fmt::Debug + Clone + wasm_bindgen::convert::FromWasmAbi;
    fn start(device: &webgpu_sys::GpuDevice, desc: &Self::Desc) -> js_sys::Promise<Self::Pipeline>;
    fn make_now(device: &webgpu_sys::GpuDevice, desc: &Self::Desc) -> Self::Pipeline;
}

#[derive(Debug)]
pub(crate) struct Render;
impl Kind for Render {
    type Desc = webgpu_sys::GpuRenderPipelineDescriptor;
    type Pipeline = webgpu_sys::GpuRenderPipeline;
    fn start(device: &webgpu_sys::GpuDevice, desc: &Self::Desc) -> js_sys::Promise<Self::Pipeline> {
        device.create_render_pipeline_async(desc)
    }
    fn make_now(device: &webgpu_sys::GpuDevice, desc: &Self::Desc) -> Self::Pipeline {
        device.create_render_pipeline(desc).unwrap()
    }
}

#[derive(Debug)]
pub(crate) struct Compute;
impl Kind for Compute {
    type Desc = webgpu_sys::GpuComputePipelineDescriptor;
    type Pipeline = webgpu_sys::GpuComputePipeline;
    fn start(device: &webgpu_sys::GpuDevice, desc: &Self::Desc) -> js_sys::Promise<Self::Pipeline> {
        device.create_compute_pipeline_async(desc)
    }
    fn make_now(device: &webgpu_sys::GpuDevice, desc: &Self::Desc) -> Self::Pipeline {
        device.create_compute_pipeline(desc)
    }
}

#[derive(Debug)]
struct Slot<K: Kind> {
    pipeline: OnceCell<K::Pipeline>,
    /// What makes it by the synchronous call, kept until it is made.
    make: RefCell<Option<(webgpu_sys::GpuDevice, K::Desc)>>,
}

impl<K: Kind> Slot<K> {
    fn get(&self) -> &K::Pipeline {
        self.pipeline.get_or_init(|| {
            let (device, desc) = self
                .make
                .borrow_mut()
                .take()
                .expect("a pipeline neither made nor makeable");
            K::make_now(&device, &desc)
        })
    }
}

/// A pipeline asked with `create*PipelineAsync` (see the module).
#[derive(Debug)]
pub struct AsyncPipeline<K: Kind>(Rc<Slot<K>>);

impl<K: Kind> Clone for AsyncPipeline<K> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<K: Kind> AsyncPipeline<K> {
    /// Asks the browser to build it on its threads; never waits.
    pub(crate) fn start(device: &webgpu_sys::GpuDevice, desc: K::Desc) -> Self {
        let promise = K::start(device, &desc);
        let slot = Rc::new(Slot::<K> {
            pipeline: OnceCell::new(),
            make: RefCell::new(Some((device.clone(), desc))),
        });
        let weak: Weak<Slot<K>> = Rc::downgrade(&slot);
        wasm_bindgen_futures::spawn_local(async move {
            let made = wasm_bindgen_futures::JsFuture::from(promise).await;
            let Some(slot) = weak.upgrade() else {
                return;
            };
            match made {
                Ok(pipeline) => {
                    // Made by the synchronous call meanwhile (someone used it): that one stays.
                    let _ = slot.pipeline.set(pipeline);
                    slot.make.borrow_mut().take();
                }
                // The synchronous call reports the error the way wgpu does (see the module).
                Err(_) => {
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

    /// The pipeline; made by the synchronous call now if the browser did not finish it yet.
    pub(crate) fn get(&self) -> &K::Pipeline {
        self.0.get()
    }
}

#[cfg(send_sync)]
unsafe impl<K: Kind> Send for AsyncPipeline<K> {}
#[cfg(send_sync)]
unsafe impl<K: Kind> Sync for AsyncPipeline<K> {}

/// The render pipeline `pipeline` waits for, if the browser still builds it (`crate::gripforge_pending`).
pub(crate) fn pending_render(pipeline: &crate::RenderPipeline) -> Option<AsyncPipeline<Render>> {
    let web = &pipeline.inner.as_webgpu_opt()?.inner;
    (!web.ready()).then(|| web.clone())
}

/// The compute pipeline `pipeline` waits for, if the browser still builds it (`crate::gripforge_pending`).
pub(crate) fn pending_compute(pipeline: &crate::ComputePipeline) -> Option<AsyncPipeline<Compute>> {
    let web = &pipeline.inner.as_webgpu_opt()?.inner;
    (!web.ready()).then(|| web.clone())
}
