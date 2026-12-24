//! 快照后台文件读写线程（只做 `std::fs` 与普通内存块，不触碰 L0 对象）。

use std::fs::{self, File};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

use nihility_iq_ze::read_at_exact;

use crate::error::EngineError;

pub struct WriteMeta {
    pub id: u64,
    pub key_hex: String,
    pub tokens: Arc<[u32]>,
    pub chain_digests: Vec<[u8; 32]>,
    pub tail_digest: [u8; 32],
    pub path: std::path::PathBuf,
    pub file_size_bytes: u64,
    pub payload_bytes: u64,
    pub header_bytes: usize,
    pub rope_delta: i32,
    pub kind: u32,
}

pub struct WriteStart {
    pub meta: WriteMeta,
    pub file: File,
    pub tmp_path: std::path::PathBuf,
}

pub enum WriteMsg {
    Start(Box<WriteStart>),
    Data(Vec<u8>),
    Finish,
}

pub struct WriteAck {
    pub meta: WriteMeta,
    pub result: Result<(), String>,
}

pub struct ReadTask {
    pub restore_id: u64,
    pub file: Arc<File>,
    pub ranges: Vec<(usize, u64, usize)>,
}

pub struct ReadOut {
    pub restore_id: u64,
    pub tag: usize,
    pub result: Result<Vec<u8>, String>,
}

pub struct SnapIoThreads {
    writer_tx: Option<SyncSender<WriteMsg>>,
    reader_tx: Option<SyncSender<ReadTask>>,
    ack_rx: mpsc::Receiver<WriteAck>,
    read_rx: Option<Receiver<ReadOut>>,
    writer_h: Option<JoinHandle<()>>,
    reader_h: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for SnapIoThreads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapIoThreads").finish_non_exhaustive()
    }
}

impl SnapIoThreads {
    pub fn spawn() -> Result<Self, EngineError> {
        let (wtx, wrx) = mpsc::sync_channel::<WriteMsg>(4);
        let (atx, arx) = mpsc::channel::<WriteAck>();
        let (rtx, rrx) = mpsc::sync_channel::<ReadTask>(8);
        let (dtx, drx) = mpsc::sync_channel::<ReadOut>(16);
        let writer_h = thread::Builder::new()
            .name("niq-kv-writer".to_owned())
            .spawn(move || writer_loop(&wrx, &atx))
            .map_err(|e| EngineError::new(format!("启动快照写线程失败: {e}")))?;
        let reader_h = thread::Builder::new()
            .name("niq-kv-reader".to_owned())
            .spawn(move || reader_loop(&rrx, &dtx))
            .map_err(|e| EngineError::new(format!("启动快照读线程失败: {e}")))?;
        Ok(Self {
            writer_tx: Some(wtx),
            reader_tx: Some(rtx),
            ack_rx: arx,
            read_rx: Some(drx),
            writer_h: Some(writer_h),
            reader_h: Some(reader_h),
        })
    }

    pub fn send_start(&self, ws: WriteStart) -> Result<(), String> {
        self.writer_tx
            .as_ref()
            .ok_or_else(|| "写线程通道已关闭".to_owned())?
            .send(WriteMsg::Start(Box::new(ws)))
            .map_err(|_| "写线程接收通道断开".to_owned())
    }

    pub fn send_data(&self, bytes: Vec<u8>) -> Result<(), String> {
        self.writer_tx
            .as_ref()
            .ok_or_else(|| "写线程通道已关闭".to_owned())?
            .send(WriteMsg::Data(bytes))
            .map_err(|_| "写线程接收通道断开".to_owned())
    }

    pub fn send_finish(&self) -> Result<(), String> {
        self.writer_tx
            .as_ref()
            .ok_or_else(|| "写线程通道已关闭".to_owned())?
            .send(WriteMsg::Finish)
            .map_err(|_| "写线程接收通道断开".to_owned())
    }

    pub fn try_ack(&self) -> Option<WriteAck> {
        self.ack_rx.try_recv().ok()
    }

    pub fn submit_read(&self, task: ReadTask) -> Result<(), String> {
        self.reader_tx
            .as_ref()
            .ok_or_else(|| "读线程通道已关闭".to_owned())?
            .send(task)
            .map_err(|_| "读线程接收通道断开".to_owned())
    }

    pub fn try_read_out(&self) -> Result<Option<ReadOut>, String> {
        match &self.read_rx {
            None => Ok(None),
            Some(rx) => match rx.try_recv() {
                Ok(v) => Ok(Some(v)),
                Err(mpsc::TryRecvError::Empty) => Ok(None),
                Err(mpsc::TryRecvError::Disconnected) => Err("读线程输出通道断开".to_owned()),
            },
        }
    }

    pub fn shutdown(&mut self) {
        self.writer_tx.take();
        self.reader_tx.take();
        if let Some(h) = self.writer_h.take() {
            drop(h.join());
        }
        self.read_rx.take();
        if let Some(h) = self.reader_h.take() {
            drop(h.join());
        }
    }
}

impl Drop for SnapIoThreads {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn writer_loop(rx: &Receiver<WriteMsg>, ack_tx: &mpsc::Sender<WriteAck>) {
    while let Ok(first) = rx.recv() {
        let WriteMsg::Start(ws) = first else {
            continue;
        };
        run_one_session(*ws, rx, ack_tx);
    }
}

fn run_one_session(ws: WriteStart, rx: &Receiver<WriteMsg>, ack_tx: &mpsc::Sender<WriteAck>) {
    let WriteStart {
        meta,
        mut file,
        tmp_path,
    } = ws;
    let final_path = meta.path.clone();
    let expected = meta.payload_bytes;
    let mut written: u64 = 0;
    let mut failed: Option<String> = None;
    loop {
        match rx.recv() {
            Ok(WriteMsg::Data(v)) => {
                if failed.is_none() {
                    match file.write_all(&v) {
                        Ok(()) => written += u64::try_from(v.len()).unwrap_or(u64::MAX),
                        Err(e) => failed = Some(format!("快照写入失败: {e}")),
                    }
                }
            }
            Ok(WriteMsg::Finish) => {
                if failed.is_none() && written != expected {
                    failed = Some(format!("快照字节数不符：写入 {written} 预期 {expected}"));
                }
                break;
            }
            Ok(WriteMsg::Start(_)) | Err(_) => {
                failed = Some("快照写入会话被异常中断".to_owned());
                break;
            }
        }
    }
    if failed.is_none()
        && let Err(e) = file.sync_all()
    {
        failed = Some(format!("快照 sync 失败: {e}"));
    }
    drop(file);
    if failed.is_none() {
        if let Err(e) = fs::rename(&tmp_path, &final_path) {
            failed = Some(format!("快照原子改名失败: {e}"));
        }
    } else {
        drop(fs::remove_file(&tmp_path));
    }
    drop(ack_tx.send(WriteAck {
        meta,
        result: failed.map_or(Ok(()), Err),
    }));
}

fn reader_loop(rx: &Receiver<ReadTask>, out_tx: &SyncSender<ReadOut>) {
    while let Ok(task) = rx.recv() {
        run_read_task(&task, out_tx);
    }
}

fn run_read_task(task: &ReadTask, out_tx: &SyncSender<ReadOut>) {
    let n = task.ranges.len();
    if n == 0 {
        return;
    }
    let cursor = AtomicUsize::new(0);
    let shared_tx = out_tx.clone();
    thread::scope(|s| {
        for _ in 0..6 {
            let cursor = &cursor;
            let tx = shared_tx.clone();
            s.spawn(move || {
                loop {
                    let i = cursor.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let (tag, off, len) = task.ranges[i];
                    let mut buf = vec![0u8; len];
                    let r = read_at_exact(&task.file, &mut buf, off)
                        .map(|_| buf)
                        .map_err(|e| e.to_string());
                    let out = ReadOut {
                        restore_id: task.restore_id,
                        tag,
                        result: r,
                    };
                    if tx.send(out).is_err() {
                        break;
                    }
                }
            });
        }
    });
}

pub fn open_snapshot_ro(path: &std::path::Path) -> std::io::Result<Arc<File>> {
    File::open(path).map(Arc::new)
}
