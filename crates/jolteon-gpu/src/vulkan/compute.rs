use super::{AccelerationStructure, Buffer, Context, Device};
use ash::vk;
use std::{cell::Cell, io::Cursor, rc::Rc};

pub(crate) struct Library;

#[derive(Clone, Copy)]
pub(crate) enum Arg<'a> {
    Buffer(&'a Buffer),
    Accel(&'a AccelerationStructure),
}

pub(crate) struct ComputePipeline {
    ctx: Rc<Context>,
    raw: Cell<vk::Pipeline>,
    code: &'static [u8],
    name: &'static str,
    layout: vk::PipelineLayout,
    bindings: vk::DescriptorSetLayout,
    count: usize,
    rays: bool,
}

#[path = "../../vulkan/spv/kernels.rs"]
mod kernels;

impl Device {
    pub(crate) fn new_compute_pipeline(
        &self,
        _: &Library,
        name: &'static str,
    ) -> Result<ComputePipeline, String> {
        let (code, count, rays) =
            kernels::lookup(name).ok_or_else(|| format!("unknown compute kernel {name}"))?;
        let dev = &self.0.raw;
        let bindings: Vec<_> = (0..count)
            .map(|i| {
                let ty = if rays && i == 0 {
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
                } else {
                    vk::DescriptorType::STORAGE_BUFFER
                };
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("{name} descriptor layout: {e}"))?;
        let mut result = ComputePipeline {
            ctx: self.0.clone(),
            raw: Cell::new(vk::Pipeline::null()),
            code,
            name,
            layout: vk::PipelineLayout::null(),
            bindings: set,
            count,
            rays,
        };
        let layouts = [set];
        unsafe {
            result.layout = dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                    None,
                )
                .map_err(|e| format!("{name} pipeline layout: {e}"))?;
        }
        Ok(result)
    }

    pub(crate) fn new_command_queue(&self) -> Result<CommandQueue, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.0.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool =
            unsafe { self.0.raw.create_command_pool(&info, None) }.map_err(|e| e.to_string())?;
        Ok(CommandQueue {
            ctx: self.0.clone(),
            pool,
        })
    }
}

impl ComputePipeline {
    fn handle(&self) -> Result<vk::Pipeline, String> {
        let pipeline = self.raw.get();
        if pipeline != vk::Pipeline::null() {
            return Ok(pipeline);
        }
        // Compile only kernels used by this process. The Rc-owned device and
        // its command queue are confined to one thread.
        let name = self.name;
        let dev = &self.ctx.raw;
        let words = ash::util::read_spv(&mut Cursor::new(self.code)).map_err(|e| e.to_string())?;
        // SAFETY: The live device owns the layout. Shader code comes from the
        // embedded SPIR-V, and the temporary module lives through pipeline creation.
        unsafe {
            let module = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| format!("{name} module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let compiled = dev.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(self.layout)],
                None,
            );
            dev.destroy_shader_module(module, None);
            let pipeline = match compiled {
                Ok(pipelines) => pipelines[0],
                Err((partial, error)) => {
                    for p in partial {
                        dev.destroy_pipeline(p, None);
                    }
                    return Err(format!("compile {name}: {error}"));
                }
            };
            self.raw.set(pipeline);
            Ok(pipeline)
        }
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe {
            self.ctx.raw.destroy_pipeline(self.raw.get(), None);
            self.ctx.raw.destroy_pipeline_layout(self.layout, None);
            self.ctx
                .raw
                .destroy_descriptor_set_layout(self.bindings, None);
        }
    }
}

pub(crate) struct CommandQueue {
    ctx: Rc<Context>,
    pool: vk::CommandPool,
}

impl CommandQueue {
    pub(super) fn submit(
        &self,
        encode: impl FnOnce(vk::CommandBuffer) -> Result<(), String>,
    ) -> Result<(), String> {
        let dev = &self.ctx.raw;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmds = unsafe { dev.allocate_command_buffers(&info) }.map_err(|e| e.to_string())?;
        let cmd = cmds[0];
        let result = (|| {
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe { dev.begin_command_buffer(cmd, &info) }.map_err(|e| e.to_string())?;
            encode(cmd)?;
            unsafe {
                dev.end_command_buffer(cmd).map_err(|e| e.to_string())?;
                dev.queue_submit(
                    self.ctx.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    vk::Fence::null(),
                )
                .map_err(|e| format!("submit Vulkan commands: {e}"))?;
                dev.queue_wait_idle(self.ctx.queue)
                    .map_err(|e| format!("wait for Vulkan commands: {e}"))
            }
        })();
        unsafe {
            dev.free_command_buffers(self.pool, &cmds);
        }
        result
    }

    pub(crate) fn dispatch_2d_args_sync(
        &self,
        pso: &ComputePipeline,
        args: &[Arg<'_>],
        w: usize,
        h: usize,
    ) -> Result<(), String> {
        self.dispatch_2d_chain_sync(&[(pso, args, w, h)])
    }

    pub(crate) fn dispatch_2d_chain_sync(
        &self,
        passes: &[(&ComputePipeline, &[Arg<'_>], usize, usize)],
    ) -> Result<(), String> {
        if passes.is_empty() {
            return Ok(());
        }
        let dev = &self.ctx.raw;
        let ray_sets = passes.iter().filter(|p| p.0.rays).count();
        let buffers: usize = passes.iter().map(|p| p.0.count).sum::<usize>() - ray_sets;
        let mut sizes = vec![vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: buffers as u32,
        }];
        if ray_sets > 0 {
            sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                descriptor_count: ray_sets as u32,
            });
        }
        let pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(passes.len() as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let result = self.submit(|cmd| {
            for &(pso, args, w, h) in passes {
                if args.len() != pso.count || !Rc::ptr_eq(&pso.ctx, &self.ctx) {
                    return Err("invalid Vulkan pass layout".into());
                }
                let groups = [w.div_ceil(8), h.div_ceil(8)];
                if groups
                    .iter()
                    .zip(self.ctx.limits.max_compute_work_group_count)
                    .any(|(&v, limit)| v > limit as usize)
                {
                    return Err("Vulkan dispatch exceeds device limits".into());
                }
                let layouts = [pso.bindings];
                let sets = unsafe {
                    dev.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&layouts),
                    )
                }
                .map_err(|e| e.to_string())?;
                let pipeline = pso.handle()?;
                for (index, arg) in args.iter().enumerate() {
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(sets[0])
                        .dst_binding(index as u32);
                    match arg {
                        Arg::Buffer(b)
                            if Rc::ptr_eq(&self.ctx, &b.ctx) && !(pso.rays && index == 0) =>
                        {
                            let info = [vk::DescriptorBufferInfo::default()
                                .buffer(b.raw)
                                .range(b.len as u64)];
                            unsafe {
                                dev.update_descriptor_sets(
                                    &[write
                                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                        .buffer_info(&info)],
                                    &[],
                                );
                            }
                        }
                        Arg::Accel(a)
                            if pso.rays && index == 0 && Rc::ptr_eq(&self.ctx, a.context()) =>
                        {
                            let handles = [a.handle()];
                            let mut as_write =
                                vk::WriteDescriptorSetAccelerationStructureKHR::default()
                                    .acceleration_structures(&handles);
                            unsafe {
                                dev.update_descriptor_sets(
                                    &[write
                                        .descriptor_type(
                                            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                                        )
                                        .descriptor_count(1)
                                        .push_next(&mut as_write)],
                                    &[],
                                );
                            }
                        }
                        _ => {
                            return Err(
                                "Vulkan resource belongs to another device or binding".into()
                            )
                        }
                    }
                }
                unsafe {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pso.layout,
                        0,
                        &sets,
                        &[],
                    );
                    dev.cmd_dispatch(cmd, groups[0] as u32, groups[1] as u32, 1);
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::HOST_READ,
                        );
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                }
            }
            Ok(())
        });
        unsafe {
            dev.destroy_descriptor_pool(pool, None);
        }
        result
    }
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        unsafe {
            self.ctx.raw.destroy_command_pool(self.pool, None);
        }
    }
}
