use super::{create_target_texture, CaptionOutput, CaptionRenderError};
use windows::core::{s, PCSTR};
use windows::Win32::Graphics::Direct3D::{
    Fxc::{D3DCompile, D3DCOMPILE_ENABLE_STRICTNESS},
    ID3DBlob, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11CommandList, ID3D11Device, ID3D11DeviceContext, ID3D11PixelShader, ID3D11Texture2D,
    ID3D11VertexShader, D3D11_VIEWPORT,
};

const SHADER: &str = r"
float4 fullscreen(uint id : SV_VertexID) : SV_Position {
    return float4(id == 1u ? 3.0 : -1.0, id == 2u ? -3.0 : 1.0, 0.0, 1.0);
}

Texture2D<float4> panel : register(t0);

float4 wideMax(float4 position : SV_Position) : SV_Target {
    int2 p = int2(position.xy) * int2(1, 2);
    const float halfUpBias = 0.25 / 255.0;
    return (panel.Load(int3(p, 0)) + panel.Load(int3(p + int2(0, 1), 0))) * 0.5 + halfUpBias;
}

uint4 texel(int2 p) {
    return uint4(round(panel.Load(int3(p, 0)) * 255.0));
}

uint4 horizontalSum(int2 p, uint columns) {
    uint4 sum = texel(p);
    if (columns == 2u) {
        sum += texel(p + int2(1, 0));
    }
    return sum;
}

float4 oddArea(int2 p, uint height, uint columns) {
    uint outputRows = (height + 1u) / 2u;
    uint above = uint(p.y) / 2u;
    uint below = outputRows - above - 1u;
    uint4 weighted = horizontalSum(p, columns) * outputRows;
    if (above != 0u) {
        weighted += horizontalSum(p - int2(0, 1), columns) * above;
    }
    if (below != 0u) {
        weighted += horizontalSum(p + int2(0, 1), columns) * below;
    }
    uint area = height * columns;
    return float4((weighted + area / 2u) / area) / 255.0;
}

float4 wideMaxOdd(float4 position : SV_Position) : SV_Target {
    uint width, height;
    panel.GetDimensions(width, height);
    return oddArea(int2(position.xy) * int2(1, 2), height, 1u);
}

float4 shrinkEven(float4 position : SV_Position) : SV_Target {
    int2 p = int2(position.xy) * 2;
    float4 pair0 = panel.Load(int3(p, 0)) + panel.Load(int3(p + int2(1, 0), 0));
    float4 pair1 = panel.Load(int3(p + int2(0, 1), 0)) + panel.Load(int3(p + int2(1, 1), 0));
    const float halfUpBias = 0.125 / 255.0;
    return (pair0 + pair1) * 0.25 + halfUpBias;
}

float4 shrink(float4 position : SV_Position) : SV_Target {
    uint width, height;
    panel.GetDimensions(width, height);
    int2 p = int2(position.xy) * 2;
    [branch]
    if ((height & 1u) == 0u) {
        uint4 sum = horizontalSum(p, 2u) + horizontalSum(p + int2(0, 1), 2u);
        return float4((sum + 2u) / 4u) / 255.0;
    }
    return oddArea(p, height, 2u);
}
";

pub(super) struct CompactPass {
    vertex: ID3D11VertexShader,
    pixel: ID3D11PixelShader,
}

pub(super) struct CompactTarget {
    texture: ID3D11Texture2D,
    size: [u32; 2],
    commands: Option<ID3D11CommandList>,
}

impl CompactTarget {
    pub(super) fn texture(&self) -> &ID3D11Texture2D {
        &self.texture
    }

    pub(super) fn size(&self) -> [u32; 2] {
        self.size
    }

    pub(super) fn detach_source(&mut self) {
        self.commands = None;
    }

    pub(super) fn draw(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        pass: &CompactPass,
        source: &ID3D11Texture2D,
    ) -> Result<(), CaptionRenderError> {
        if self.commands.is_none() {
            self.commands = Some(pass.commands(device, source, &self.texture, self.size)?);
        }
        unsafe { context.ExecuteCommandList(self.commands.as_ref().unwrap(), true) };
        Ok(())
    }
}

impl CompactPass {
    pub(super) fn new(
        device: &ID3D11Device,
        output: CaptionOutput,
        even_unorm: bool,
    ) -> Result<Self, CaptionRenderError> {
        let entry = match (output, even_unorm) {
            (CaptionOutput::Half, true) => s!("shrinkEven"),
            (CaptionOutput::Half, false) => s!("shrink"),
            (CaptionOutput::WideMax, true) => s!("wideMax"),
            (CaptionOutput::WideMax, false) => s!("wideMaxOdd"),
        };
        let vertex = compile(s!("fullscreen"), s!("vs_4_0"))?;
        let pixel = compile(entry, s!("ps_4_0"))?;
        Ok(Self {
            vertex: create("compact_vertex_shader", |out| unsafe {
                device.CreateVertexShader(bytecode(&vertex), None, Some(out))
            })?,
            pixel: create("compact_pixel_shader", |out| unsafe {
                device.CreatePixelShader(bytecode(&pixel), None, Some(out))
            })?,
        })
    }

    pub(super) fn target(
        device: &ID3D11Device,
        size: [u32; 2],
    ) -> Result<CompactTarget, CaptionRenderError> {
        let texture = create_target_texture(device, size[0], size[1])?;
        Ok(CompactTarget {
            texture,
            size,
            commands: None,
        })
    }

    fn commands(
        &self,
        device: &ID3D11Device,
        full: &ID3D11Texture2D,
        texture: &ID3D11Texture2D,
        [width, height]: [u32; 2],
    ) -> Result<ID3D11CommandList, CaptionRenderError> {
        let source = create("compact_source_view", |out| unsafe {
            device.CreateShaderResourceView(full, None, Some(out))
        })?;
        let destination = create("compact_target_view", |out| unsafe {
            device.CreateRenderTargetView(texture, None, Some(out))
        })?;
        let recorder = create("compact_context", |out| unsafe {
            device.CreateDeferredContext(0, Some(out))
        })?;
        let viewport = D3D11_VIEWPORT {
            Width: width as f32,
            Height: height as f32,
            MaxDepth: 1.0,
            ..Default::default()
        };
        unsafe {
            recorder.OMSetRenderTargets(Some(&[Some(destination)]), None);
            recorder.RSSetViewports(Some(&[viewport]));
            recorder.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            recorder.VSSetShader(&self.vertex, None);
            recorder.PSSetShader(&self.pixel, None);
            recorder.PSSetShaderResources(0, Some(&[Some(source)]));
            recorder.Draw(3, 0);
        }
        create("compact_commands", |out| unsafe {
            recorder.FinishCommandList(false, Some(out))
        })
    }
}

fn create<T>(
    stage: &'static str,
    call: impl FnOnce(&mut Option<T>) -> windows::core::Result<()>,
) -> Result<T, CaptionRenderError> {
    let mut object = None;
    call(&mut object).map_err(|e| CaptionRenderError::from_windows(stage, e))?;
    object.ok_or_else(|| CaptionRenderError::Init(format!("{stage} returned no object")))
}

fn compile(entry: PCSTR, profile: PCSTR) -> Result<ID3DBlob, CaptionRenderError> {
    create("compact_compile", |out| unsafe {
        D3DCompile(
            SHADER.as_ptr().cast(),
            SHADER.len(),
            PCSTR::null(),
            None,
            None,
            entry,
            profile,
            D3DCOMPILE_ENABLE_STRICTNESS,
            0,
            out,
            None,
        )
    })
}

fn bytecode(blob: &ID3DBlob) -> &[u8] {
    unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()) }
}
