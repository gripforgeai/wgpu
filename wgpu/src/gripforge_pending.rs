//! GripForge (not in wgpu 30.0.1): a render or compute pipeline the browser still builds.
//!
//! On WebGL2 with `KHR_parallel_shader_compile`, `Device::create_render_pipeline` only starts the GL program's link
//! (wgpu-hal `gles/gripforge_link.rs`): asking its status right away would block the thread for the whole link. The
//! pipeline cache of the engine takes the pipeline it just made with [`take_pending_pipeline`] and draws with it once
//! [`PendingPipeline::ready`] says so. On WebGPU a render or compute pipeline is asked with
//! `createRenderPipelineAsync` / `createComputePipelineAsync` (`backend/webgpu/gripforge_async.rs`) and is pending
//! until its promise is resolved. Elsewhere (native, a browser without the extension) nothing is pending.

#[cfg(webgpu)]
use crate::backend::webgpu::gripforge_async::{AsyncPipeline, Compute, Render};

/// The pipeline just made, given to [`take_pending_pipeline`].
#[derive(Debug, Clone, Copy)]
pub enum MadePipeline<'a> {
    /// Made by `Device::create_render_pipeline`.
    Render(&'a crate::RenderPipeline),
    /// Made by `Device::create_compute_pipeline`.
    Compute(&'a crate::ComputePipeline),
}

/// A WebGPU pipeline whose promise is not resolved yet.
#[cfg(webgpu)]
#[derive(Debug, Clone)]
enum WebPending {
    Render(AsyncPipeline<Render>),
    Compute(AsyncPipeline<Compute>),
}

/// A render or compute pipeline the browser still builds (see the module).
#[derive(Debug, Clone)]
pub struct PendingPipeline {
    #[cfg(webgl)]
    gl: Option<hal::gles::PendingProgram>,
    #[cfg(webgpu)]
    web: Option<WebPending>,
}

impl PendingPipeline {
    /// Whether the browser finished building it. Never waits.
    pub fn ready(&self) -> bool {
        #[cfg(webgl)]
        if let Some(gl) = &self.gl {
            return gl.ready();
        }
        #[cfg(webgpu)]
        match &self.web {
            Some(WebPending::Render(p)) => return p.ready(),
            Some(WebPending::Compute(p)) => return p.ready(),
            None => {}
        }
        true
    }

    /// Waits until it is built, or on WebGPU makes it the usual way now (for someone who must have it now).
    pub fn finish(&self) {
        #[cfg(webgl)]
        if let Some(gl) = &self.gl {
            gl.finish();
        }
        #[cfg(webgpu)]
        match &self.web {
            Some(WebPending::Render(p)) => {
                p.get();
            }
            Some(WebPending::Compute(p)) => {
                p.get();
            }
            None => {}
        }
    }
}

/// The pipeline this thread made last with `Device::create_render_pipeline` / `create_compute_pipeline`, given as
/// `made`, when the browser still builds it; taken. Call it right after the creation, on the same thread (`None`
/// only forgets what an earlier creation left).
pub fn take_pending_pipeline(
    #[cfg_attr(not(webgpu), allow(unused_variables))] made: Option<MadePipeline<'_>>,
) -> Option<PendingPipeline> {
    let pending = PendingPipeline {
        #[cfg(webgl)]
        gl: hal::gles::take_pending_program(),
        #[cfg(webgpu)]
        web: match made {
            Some(MadePipeline::Render(p)) => {
                crate::backend::webgpu::gripforge_async::pending_render(p).map(WebPending::Render)
            }
            Some(MadePipeline::Compute(p)) => {
                crate::backend::webgpu::gripforge_async::pending_compute(p).map(WebPending::Compute)
            }
            None => None,
        },
    };
    #[allow(unused_mut, reason = "neither web backend is built (native): nothing is ever pending")]
    let mut some = false;
    #[cfg(webgl)]
    {
        some |= pending.gl.is_some();
    }
    #[cfg(webgpu)]
    {
        some |= pending.web.is_some();
    }
    some.then_some(pending)
}
