use super::{DecSink, JobCtx, JobSink};
use crate::server::job_types::{DecisionFail, DecisionHttpJob, GenerateJob};
use crate::server::stream::DeltaMsg;
use nihility_iq_engine::engine::{Engine, EngineEvent, EngineJobSpec, JobKind};
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::vision::MultimodalRequest;
use std::sync::Arc;
use std::sync::mpsc;

pub(super) fn submit_generate(engine: &mut Engine, job: GenerateJob, ctxs: &mut Vec<JobCtx>) {
    let GenerateJob {
        prompt_ids,
        mm,
        sample,
        max_new,
        stop,
        cancel,
        out,
    } = job;
    let (prompt_ids, mm_data) = match mm {
        Some(mm) => {
            let req = MultimodalRequest {
                messages: &mm.messages,
                opts: &mm.opts,
                images: &mm.images,
            };
            match engine.prepare_multimodal_job(req) {
                Ok(pair) => pair,
                Err(e) => {
                    drop(out.send(DeltaMsg::Failed { message: e.message }));
                    return;
                }
            }
        }
        None => (prompt_ids, None),
    };
    let (tx, rx) = mpsc::channel::<EngineEvent>();
    let spec = EngineJobSpec {
        kind: JobKind::Generate,
        prompt_ids,
        mm: mm_data,
        sample,
        max_new,
        stop,
        cancel: Arc::clone(&cancel),
        out: tx,
        state_prefix_len: None,
        json_schema: None,
    };
    match engine.enqueue_job(spec) {
        Ok(_) => ctxs.push(JobCtx {
            sink: JobSink::Gen(out),
            rx,
            cancel,
            done: false,
        }),
        Err(e) => {
            drop(out.send(DeltaMsg::Failed { message: e.message }));
        }
    }
}

fn exact_state_prefix_len(engine: &Engine, prompt_text: &str, ids: &[u32]) -> Option<usize> {
    const MARK: &str = "\n[/state]\n[question]";
    let idx = prompt_text.find(MARK)?;
    let end = idx + "\n[/state]".len();
    let prefix_str = &prompt_text[..end];
    let pids = engine.tokenizer().encode_special_aware(prefix_str).ok()?;
    let p = pids.len();
    if p >= 64 && p < ids.len() && ids.starts_with(&pids) {
        Some(p)
    } else {
        None
    }
}

pub(super) fn submit_decision(
    engine: &mut Engine,
    job: DecisionHttpJob,
    sample: SampleParams,
    ctxs: &mut Vec<JobCtx>,
) {
    let DecisionHttpJob {
        prompt_text,
        images,
        spec: dspec,
        state_prefix_text,
        cancel,
        reply,
        log_ctx,
    } = job;
    let (prompt_ids, mm_data) = match engine.prepare_raw_mm(&prompt_text, &images) {
        Ok(pair) => pair,
        Err(e) => {
            drop(reply.send(Err(DecisionFail {
                bad_request: true,
                message: e.message,
            })));
            return;
        }
    };
    let state_prefix_len = if state_prefix_text.is_some() {
        exact_state_prefix_len(engine, &prompt_text, &prompt_ids)
    } else {
        None
    };
    let (tx, rx) = mpsc::channel::<EngineEvent>();
    let spec = EngineJobSpec {
        kind: JobKind::Decision(dspec),
        prompt_ids,
        mm: mm_data,
        sample,
        max_new: 1,
        stop: Vec::new(),
        cancel: Arc::clone(&cancel),
        out: tx,
        state_prefix_len,
        json_schema: None,
    };
    match engine.enqueue_job(spec) {
        Ok(_) => ctxs.push(JobCtx {
            sink: JobSink::Dec(Box::new(DecSink {
                reply: Some(reply),
                answer: None,
                hidden: None,
                log_ctx,
            })),
            rx,
            cancel,
            done: false,
        }),
        Err(e) => {
            drop(reply.send(Err(DecisionFail {
                bad_request: true,
                message: e.message,
            })));
        }
    }
}
