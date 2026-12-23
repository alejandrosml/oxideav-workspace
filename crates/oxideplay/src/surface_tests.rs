//! Pictures in a decoder's own buffers, through the real executor,
//! [`ChannelSink`], [`PlayerEngine`] and [`Composite`]: a video engine
//! that draws from them gets them as they are, any other one gets
//! copies, and nobody gets one unless the player asked.

use std::ptr::NonNull;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use oxideav::Registries;
use oxideav::pipeline::{Executor, Job};
use oxideav_core::{
    CodecCapabilities, CodecId, CodecInfo, CodecParameters, Decoder, Error, Frame, ObjectRef,
    Packet, Result, SurfaceFrame, SurfaceHandle, SurfaceKind, VideoFrame, VideoPlane, VideoSurface,
};

use crate::drivers::engine::{Composite, VideoEngine};
use crate::engine::{EngineMsg, PlayerEngine};
use crate::job_sink::ChannelSink;
use crate::media_controls::{NoopMediaControls, TrackInfo};

/// Stands for a pixel buffer: one grey level.
#[derive(Debug)]
struct Buffer(u8);

impl VideoSurface for Buffer {
    fn handle(&self) -> SurfaceHandle<'_> {
        // SAFETY: nothing in this test looks behind the pointer.
        SurfaceHandle::CvPixelBuffer(unsafe { ObjectRef::new(NonNull::from(self).cast()) })
    }
    fn to_video_frame(&self) -> Result<VideoFrame> {
        let plane = |stride, len| VideoPlane {
            stride,
            data: vec![self.0; len],
        };
        Ok(VideoFrame {
            pts: None,
            planes: vec![plane(128, 128 * 96), plane(64, 64 * 48), plane(64, 64 * 48)],
        })
    }
}

/// One picture a packet, whatever the packet says.
struct Hardware {
    codec: CodecId,
    surfaces: bool,
    ready: Option<Frame>,
    count: u8,
}

impl Decoder for Hardware {
    fn codec_id(&self) -> &CodecId {
        &self.codec
    }
    fn send_packet(&mut self, p: &Packet) -> Result<()> {
        let surface = SurfaceFrame::new(p.pts, Arc::new(Buffer(self.count)));
        self.count += 1;
        let frame = Frame::Surface(surface);
        self.ready = Some(if self.surfaces {
            frame
        } else {
            frame.into_memory()?
        });
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        self.ready.take().ok_or(Error::NeedMore)
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

fn hardware(p: &CodecParameters) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(Hardware {
        codec: p.codec_id.clone(),
        surfaces: !p.accepted_surfaces.is_empty(),
        ready: None,
        count: 0,
    }))
}

#[derive(Default)]
struct Log {
    copies: Vec<u8>,
    surfaces: Vec<String>,
}

type SharedLog = Arc<Mutex<Log>>;

/// A video engine that never heard of surfaces.
struct Plain(SharedLog);

impl VideoEngine for Plain {
    fn present(&mut self, frame: &VideoFrame) -> Result<()> {
        let grey = frame.planes[0].data[0];
        self.0.lock().unwrap().copies.push(grey);
        Ok(())
    }
    fn drains_immediately(&self) -> bool {
        true
    }
}

/// One that draws from them.
struct Importing(Plain);

impl VideoEngine for Importing {
    fn present(&mut self, frame: &VideoFrame) -> Result<()> {
        self.0.present(frame)
    }
    fn present_surface(&mut self, picture: &SurfaceFrame) -> Result<()> {
        let name = format!("{:?}", picture.surface);
        self.0.0.lock().unwrap().surfaces.push(name);
        Ok(())
    }
    fn drains_immediately(&self) -> bool {
        true
    }
}

/// Play the 25-picture clip.
fn play(ask: Vec<SurfaceKind>, engine: fn(SharedLog) -> Box<dyn VideoEngine>) -> Log {
    let clip = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oxideav-cli/tests/fixtures/h264_testsrc_128x96_25f.mp4");
    let mut reg = Registries::new();
    oxideav_meta::register_all(&mut reg);
    reg.codecs.register(
        CodecInfo::new(CodecId::new("h264"))
            .capabilities(
                CodecCapabilities::video("mock_hw")
                    .with_decode()
                    .with_hardware(true)
                    .with_priority(-1),
            )
            .decoder(hardware),
    );
    let job = serde_json::json!({ "@display": { "video": [{ "from": clip.to_str() }] } });
    let job = Job::from_json(&job.to_string()).expect("job");
    let (tx, rx) = mpsc::sync_channel::<EngineMsg>(32);
    let handle = Executor::new(&job, &reg)
        .with_sink_override(
            "@display",
            Box::new(ChannelSink::new(tx).with_surfaces(ask)),
        )
        .with_threads(2)
        .spawn()
        .expect("spawn");
    let streams = crate::wait_for_started(&rx).expect("started");
    let log = SharedLog::default();
    PlayerEngine::new(
        Box::new(Composite::new(Some(engine(log.clone())), None)),
        handle,
        rx,
        &streams,
        None,
        #[cfg(not(target_os = "fullrust"))]
        None,
        Box::new(NoopMediaControls),
        TrackInfo::default(),
    )
    .run()
    .expect("play");
    std::mem::take(&mut *log.lock().unwrap())
}

#[test]
fn surfaces_reach_the_engines_that_draw_from_them_and_only_those() {
    let all: Vec<u8> = (0..25).collect();
    let ask = || vec![SurfaceKind::CvPixelBuffer];
    let importing = |log| -> Box<dyn VideoEngine> { Box::new(Importing(Plain(log))) };
    let plain = |log| -> Box<dyn VideoEngine> { Box::new(Plain(log)) };

    let log = play(ask(), importing);
    let names: Vec<String> = all.iter().map(|n| format!("Buffer({n})")).collect();
    assert_eq!(log.surfaces, names);
    assert!(log.copies.is_empty());

    let log = play(ask(), plain);
    assert_eq!(log.copies, all);

    let log = play(Vec::new(), importing);
    assert_eq!(log.copies, all);
    assert!(log.surfaces.is_empty());
}
