//! Draw a decoder's `CVPixelBuffer` where it is.
//!
//! Core Video wraps each plane of the buffer as a Metal texture over the
//! same memory (`CVMetalTextureCacheCreateTextureFromImage`), and wgpu
//! adopts those textures, so [`YuvPass`] samples what the hardware
//! decoder wrote: nothing is copied on the way to the screen.
//!
//! Two things have to outlive the GPU's use of a picture, by Core
//! Video's rules: the `CVMetalTexture`s, and the pixel buffer, which the
//! decoder would otherwise fill with another picture. Both are kept
//! while the picture is on screen and let go once the GPU has finished
//! the work submitted up to the moment the next one took its place.
//!
//! Every step can fail (another graphics backend, a layout without a
//! two-plane texture form, a system without the calls); the caller then
//! shows a copy. The frameworks are loaded at run time, like the
//! player's other macOS code.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::OnceLock;

use dlsym::Library;
use oxideav_core::{SurfaceFrame, SurfaceHandle};
use wgpu::hal::api::Metal;

use crate::drivers::yuv_color::SampleDepth;
use crate::drivers::yuv_pass::{SourceShape, YuvPass};

type Ref = *mut c_void;
type HalDevice = <Metal as wgpu::hal::Api>::Device;

/// The system calls used, by their C signatures.
struct Calls {
    /// `CVMetalTextureCacheCreate`
    cache_create: unsafe extern "C" fn(Ref, Ref, Ref, Ref, *mut Ref) -> i32,
    /// `CVMetalTextureCacheCreateTextureFromImage`
    #[allow(clippy::type_complexity)]
    texture_from_image:
        unsafe extern "C" fn(Ref, Ref, Ref, Ref, usize, usize, usize, usize, *mut Ref) -> i32,
    /// `CVMetalTextureGetTexture`
    metal_texture: unsafe extern "C" fn(Ref) -> Ref,
    /// `CVPixelBufferGetPixelFormatType`
    pixel_format: unsafe extern "C" fn(Ref) -> u32,
    /// `CVPixelBufferGetWidthOfPlane`, `CVPixelBufferGetHeightOfPlane`
    plane_width: unsafe extern "C" fn(Ref, usize) -> usize,
    plane_height: unsafe extern "C" fn(Ref, usize) -> usize,
    /// `CFRelease`
    release: unsafe extern "C" fn(Ref),
    /// `objc_retain`
    objc_retain: unsafe extern "C" fn(Ref) -> Ref,
    _libraries: [Library; 3],
}

fn calls() -> Result<&'static Calls, &'static str> {
    static CALLS: OnceLock<Result<Calls, String>> = OnceLock::new();
    CALLS
        .get_or_init(load)
        .as_ref()
        .map_err(|e: &String| e.as_str())
}

fn load() -> Result<Calls, String> {
    // SAFETY: system libraries, whose initialisers have no preconditions.
    let open = |path: &str| unsafe { Library::open(path) }.map_err(|e| format!("{path}: {e}"));
    let cv = open("/System/Library/Frameworks/CoreVideo.framework/CoreVideo")?;
    let cf = open("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")?;
    let objc = open("/usr/lib/libobjc.A.dylib")?;
    macro_rules! call {
        ($lib:expr, $name:literal) => {
            // SAFETY: the field's type is the C signature of the symbol,
            // and the libraries are kept next to the pointers.
            unsafe {
                $lib.get($name)
                    .map_err(|e| format!("{}: {e}", $name))?
                    .into_inner()
            }
        };
    }
    Ok(Calls {
        cache_create: call!(cv, "CVMetalTextureCacheCreate"),
        texture_from_image: call!(cv, "CVMetalTextureCacheCreateTextureFromImage"),
        metal_texture: call!(cv, "CVMetalTextureGetTexture"),
        pixel_format: call!(cv, "CVPixelBufferGetPixelFormatType"),
        plane_width: call!(cv, "CVPixelBufferGetWidthOfPlane"),
        plane_height: call!(cv, "CVPixelBufferGetHeightOfPlane"),
        release: call!(cf, "CFRelease"),
        objc_retain: call!(objc, "objc_retain"),
        _libraries: [cv, cf, objc],
    })
}

/// One owned reference to a Core Foundation object.
struct Owned(Ref, &'static Calls);

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: made from a `Create` call's result, not null.
        unsafe { (self.1.release)(self.0) }
    }
}

/// What the picture on screen is drawn from.
struct Shown {
    _textures: [Owned; 2],
    _picture: SurfaceFrame,
}

// SAFETY: moved to whichever thread finds the GPU done with it, only to
// be dropped there; `CFRelease` may be called from any thread.
unsafe impl Send for Shown {}

/// Texture formats of the luma and the interleaved chroma plane, for
/// Metal and for wgpu, and where the samples sit in them.
struct Layout {
    planes: [(usize, wgpu::TextureFormat); 2],
    depth: SampleDepth,
}

/// The layout of a `kCVPixelFormatType_*` buffer, `None` when it does
/// not come as those two planes.
fn layout(fourcc: u32) -> Option<Layout> {
    use wgpu::TextureFormat as T;
    match &fourcc.to_be_bytes() {
        // MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm.
        b"420v" | b"420f" | b"422v" | b"422f" | b"444v" | b"444f" => Some(Layout {
            planes: [(10, T::R8Unorm), (30, T::Rg8Unorm)],
            depth: SampleDepth::EIGHT,
        }),
        // MTLPixelFormatR16Unorm, MTLPixelFormatRG16Unorm: 10 bits in the
        // high end of 16, or all 16.
        b"x420" | b"xf20" | b"x422" | b"xf22" | b"x444" | b"xf44" | b"sv22" | b"sv44" => {
            Some(Layout {
                planes: [(20, T::R16Unorm), (60, T::Rg16Unorm)],
                depth: SampleDepth::HIGH_BITS,
            })
        }
        _ => None,
    }
}

#[derive(Default)]
pub struct Importer {
    /// `CVMetalTextureCache` of the renderer's device.
    cache: Option<Owned>,
    shown: Option<Shown>,
    /// How it went, by the last line printed: `true` for imported.
    told: Option<bool>,
}

impl Importer {
    /// Have `yuv` draw `picture` from its own buffer. `false` when that
    /// cannot be done. Says on stderr which of the two it is, with the
    /// reason, the first time and whenever that changes.
    pub fn show(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        yuv: &mut YuvPass,
        picture: &SurfaceFrame,
        shape: SourceShape,
    ) -> bool {
        let next = self.import(device, yuv.samples_deep_textures(), picture, shape);
        let done = match next {
            Ok(([luma, chroma], depth, shown)) => {
                if self.told.replace(true) != Some(true) {
                    eprintln!("oxideplay: pictures are drawn from the decoder's own buffers");
                }
                yuv.show(device, luma, chroma, shape, depth);
                self.shown.replace(shown)
            }
            Err(why) => {
                if self.told.replace(false) != Some(false) {
                    eprintln!("oxideplay: pictures are copied to the GPU ({why})");
                }
                return false;
            }
        };
        if let Some(done) = done {
            // Every submission that draws from it has been made.
            queue.on_submitted_work_done(move || drop(done));
        }
        true
    }

    #[allow(clippy::type_complexity)]
    fn import(
        &mut self,
        device: &wgpu::Device,
        deep: bool,
        picture: &SurfaceFrame,
        shape: SourceShape,
    ) -> Result<([wgpu::Texture; 2], SampleDepth, Shown), String> {
        let calls = calls()?;
        let SurfaceHandle::CvPixelBuffer(buffer) = picture.surface.handle() else {
            return Err("not a pixel buffer".into());
        };
        let buffer = buffer.as_ptr();
        // SAFETY: the handle vouches for a live pixel buffer.
        let (fourcc, size) = unsafe {
            (
                (calls.pixel_format)(buffer),
                (
                    (calls.plane_width)(buffer, 0),
                    (calls.plane_height)(buffer, 0),
                ),
            )
        };
        let layout = layout(fourcc).ok_or_else(|| format!("pixel format {fourcc:#010x}"))?;
        if layout.depth != SampleDepth::EIGHT && !deep {
            return Err("no 16-bit textures".into());
        }
        if size != (shape.width as usize, shape.height as usize) {
            return Err(format!("{size:?} buffer for {shape:?}"));
        }
        // SAFETY: the device is only asked for its Metal object.
        let hal = unsafe { device.as_hal::<Metal>() }.ok_or("not a Metal device")?;
        if self.cache.is_none() {
            let metal: Ref = std::ptr::from_ref(&**hal.raw_device()).cast_mut().cast();
            let mut cache = null_mut();
            // SAFETY: a live MTLDevice; the other arguments are optional.
            let status = unsafe {
                (calls.cache_create)(null_mut(), null_mut(), metal, null_mut(), &mut cache)
            };
            if status != 0 || cache.is_null() {
                return Err(format!("CVMetalTextureCacheCreate: {status}"));
            }
            self.cache = Some(Owned(cache, calls));
        }
        let cache = self.cache.as_ref().map_or(null_mut(), |c| c.0);
        let plane = |index: usize| -> Result<(wgpu::Texture, Owned), String> {
            let (metal_format, format) = layout.planes[index];
            // SAFETY: a live cache of this device, a live pixel buffer and
            // one of its planes. The texture Core Video returns belongs to
            // its CVMetalTexture; wgpu gets a reference of its own.
            unsafe {
                let width = (calls.plane_width)(buffer, index);
                let height = (calls.plane_height)(buffer, index);
                let mut wrapped = null_mut();
                let status = (calls.texture_from_image)(
                    null_mut(),
                    cache,
                    buffer,
                    null_mut(),
                    metal_format,
                    width,
                    height,
                    index,
                    &mut wrapped,
                );
                if status != 0 || wrapped.is_null() {
                    return Err(format!(
                        "CVMetalTextureCacheCreateTextureFromImage: {status}"
                    ));
                }
                let wrapped = Owned(wrapped, calls);
                let texture = (calls.metal_texture)(wrapped.0);
                if texture.is_null() {
                    return Err("CVMetalTextureGetTexture".into());
                }
                let texture = (calls.objc_retain)(texture);
                let texture = adopt(device, texture, format, width as u32, height as u32);
                Ok((texture, wrapped))
            }
        };
        let (luma, luma_ref) = plane(0)?;
        let (chroma, chroma_ref) = plane(1)?;
        let shown = Shown {
            _textures: [luma_ref, chroma_ref],
            _picture: picture.clone(),
        };
        Ok(([luma, chroma], layout.depth, shown))
    }
}

/// Make a wgpu texture of a Metal one.
///
/// # Safety
/// `texture` must be an owned reference to an `MTLTexture` of `device`
/// with this format and size, one mip level, readable by shaders.
unsafe fn adopt(
    device: &wgpu::Device,
    texture: Ref,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::Texture {
    /// `MTLTextureType2D`
    const TYPE_2D: usize = 2;
    let texture = unsafe {
        HalDevice::texture_from_raw(
            same_bits(texture),
            format,
            same_bits(TYPE_2D),
            1,
            1,
            wgpu::hal::CopyExtent {
                width,
                height,
                depth: 1,
            },
        )
    };
    let desc = wgpu::TextureDescriptor {
        label: Some("decoded-plane"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };
    unsafe { device.create_texture_from_hal::<Metal>(texture, &desc) }
}

/// `value` as the binding type wgpu-hal's signature asks for: a
/// `Retained` object, which is one non-null pointer, or an enumeration,
/// which is one `NSUInteger`. Naming those types would take a direct
/// dependency on the binding crates.
///
/// # Safety
/// The bits of `value` must be a valid `T`.
unsafe fn same_bits<V, T>(value: V) -> T {
    const { assert!(size_of::<V>() == size_of::<T>() && align_of::<V>() == align_of::<T>()) };
    unsafe { std::mem::transmute_copy(&std::mem::ManuallyDrop::new(value)) }
}
