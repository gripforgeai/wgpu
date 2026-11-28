//! GripForge (MOT-133, written here, not in wgpu 30.0.1): the WebGPU backend destroys a buffer once nothing uses it.
//!
//! Upstream, dropping a [`super::WebBuffer`] does nothing (`impl Drop for WebBuffer { /* no-op */ }`): the
//! `GPUBuffer` stays in video memory until the JavaScript garbage collector takes its wrapper, and that collector
//! runs on the pressure of the JavaScript heap, not of the graphics card. A Bevy frame on WebGPU makes buffers it
//! drops a frame later (the clustering of the lights: five per view and per frame; a material changed every frame:
//! two), so the card filled: 5 GB in 40 s on an 8 GB card (the GripForge showcase), on every demo of the site.
//!
//! Here, as wgpu-core does natively, a buffer lives as long as a Rust handle or a bind group holds it: the buffer and
//! every bind group made with it share a [`BufferLife`]. When the last one goes, the buffer waits for two queue
//! submissions, then is destroyed. Two, because commands recorded with it may still be waiting for the next submit
//! (WebGPU itself keeps a destroyed buffer until the work already submitted is done).
use super::webgpu_sys;
use alloc::{rc::Rc, vec::Vec};

/// What keeps one `GPUBuffer` alive: held by its `WebBuffer` (and its clones) and by the bind groups that bind it.
#[derive(Debug)]
pub(crate) struct BufferLife(webgpu_sys::GpuBuffer);

impl BufferLife {
    pub(crate) fn new(buffer: &webgpu_sys::GpuBuffer) -> Rc<Self> {
        Rc::new(Self(buffer.clone()))
    }
}

/// The lives of the buffers a bind group binds.
pub(crate) fn of(desc: &crate::BindGroupDescriptor<'_>) -> Vec<Rc<BufferLife>> {
    desc.entries
        .iter()
        .filter_map(|entry| match &entry.resource {
            crate::BindingResource::Buffer(binding) => {
                Some(binding.buffer.inner.as_webgpu().life.clone())
            }
            _ => None,
        })
        .collect()
}

#[cfg(std)]
mod dead {
    use super::webgpu_sys::GpuBuffer;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    /// The buffers dropped since the last submit, and those dropped before it (destroyed after the next one).
    #[derive(Default)]
    struct Dead {
        dropped: Vec<GpuBuffer>,
        waiting: Vec<GpuBuffer>,
    }

    std::thread_local! {
        static DEAD: RefCell<Dead> = RefCell::new(Dead::default());
    }

    pub(super) fn dropped(buffer: GpuBuffer) {
        DEAD.with(|d| d.borrow_mut().dropped.push(buffer));
    }

    pub(super) fn submitted() {
        let ready = DEAD.with(|d| {
            let mut d = d.borrow_mut();
            let dropped = core::mem::take(&mut d.dropped);
            core::mem::replace(&mut d.waiting, dropped)
        });
        for buffer in ready {
            buffer.destroy();
        }
    }
}

#[cfg(not(std))]
mod dead {
    // Without std (no thread-local storage): as upstream, the garbage collector frees them.
    pub(super) fn dropped(_: super::webgpu_sys::GpuBuffer) {}
    pub(super) fn submitted() {}
}

impl Drop for BufferLife {
    fn drop(&mut self) {
        dead::dropped(self.0.clone());
    }
}

/// After each `GPUQueue.submit`: destroys the buffers dropped before the previous one.
pub(crate) fn submitted() {
    dead::submitted();
}
