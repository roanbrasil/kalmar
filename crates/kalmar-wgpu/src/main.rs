//! Native Metal, Vulkan and DX12 worker. Device selection is explicit.
#[path = "../../kalmar-compute/src/protocol.rs"]
mod protocol;
use wgpu::{util::DeviceExt, *};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let instance = Instance::default();
    let mut adapters = instance.enumerate_adapters(Backends::PRIMARY);
    if std::env::args().nth(1).as_deref() == Some("list") {
        for (i, a) in adapters.iter().enumerate() {
            println!("{i} {:?}", a.get_info());
        }
        return Ok(());
    }
    protocol::serve(|op, id, m, k, n, a, b| {
        if op != "tensor" || id >= adapters.len() {
            return Err("invalid adapter or operation".into());
        }
        let adapter = adapters.remove(id);
        eprintln!("{:?}", adapter.get_info());
        let (device, queue) =
            pollster::block_on(adapter.request_device(&DeviceDescriptor::default(), None))?;
        let src = format!(
            r#"
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) p:vec3<u32>){{
 if(p.x>={n}u || p.y>={m}u){{return;}}
 var s=0.0;
 for(var j=0u;j<{k}u;j++){{s+=a[p.y*{k}u+j]*b[j*{n}u+p.x];}}
 y[p.y*{n}u+p.x]=s;
}}"#
        );
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: "main",
        });
        let input = |v: &[f32]| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: None,
                usage: BufferUsages::STORAGE,
                contents: &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            })
        };
        let size = u64::from(m * n) * 4;
        let output = |usage| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                usage,
                size,
                mapped_at_creation: false,
            })
        };
        let y = output(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let read = output(BufferUsages::COPY_DST | BufferUsages::MAP_READ);
        let (a, b) = (input(a), input(b));
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[(0, &a), (1, &b), (2, &y)].map(|(binding, buf)| BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            }),
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(n.div_ceil(8), m.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&y, 0, &read, 0, size);
        queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(Maintain::Wait);
        rx.recv()??;
        let result = slice
            .get_mapped_range()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok(result)
    })
}
