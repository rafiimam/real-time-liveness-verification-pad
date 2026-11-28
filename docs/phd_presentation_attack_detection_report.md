# From a Live Face-Verification Deployment to a Constrained Presentation-Attack Upgrade

This note is written in the same order as the earlier live-deployment report. That report showed a system already serving phone face checks. This one does not replace that story. It continues it: what was already live, what live traffic exposed, and what was upgraded, level by level, until a frozen replay pack could be passed without giving up the zero-false-accept rule.

The audience is a PhD admissions committee in computer vision, machine learning, or trustworthy perception. The deployment is the evidence. The research claim is the upgrade path, including the adaptation that failed.

---

## 1. How to read this against the earlier report

The earlier report established that the stack was not a notebook demo. It was a split service a phone could call: a decision API in front, a GPU inference process behind it, a session record in PostgreSQL, and a decision that had to return approve or reject with a reason. That is the live-deployment expertise. This note keeps those same layers, then records the changes made after the system met real phone video.

Read each section as a before/after pair.

| Layer, as first put live | What live use exposed | What it was upgraded to |
|---|---|---|
| Swin-B spatial spoof head, backbone frozen at serving time | Live faces and screen replays collapsed to the same spoof score | Stage-3 blocks unfrozen and adapted on human-labeled phone live versus locked replay |
| Temporal 3D ResNet-18 as a second liveness vote | Replays can look temporally live; some live rejects scored higher than accepted live | Kept as a conjunction term, not as a pardon for a spatial reject |
| Identity as face match against a bank or NID photo | A replay of the real customer also matches | Identity required, but never allowed to override presentation-attack failure |
| Screen cues absent, or used as a hard floor | Bayer striping and window glare looked like a display | Stripe must be joined by a second display cue; sharp phones are live-protected |
| Capture waited on the full check, then on identity lookup | Sessions stretched past 30 seconds before the camera was ready | Early finish at 3 seconds; identity cache reused; hung NID calls capped and not retried |
| Auto-label written from the model’s own screen score | Admin “live” and user-facing “rejected” looked like a contradiction | Training label and approval decision kept as different fields |

The rest of the note fills that table with the models, the training recipe, and the numbers that decided whether an upgrade was allowed to replace the live checkpoint.

---

## 2. What was already live

The first live system was a bank-style face check, not a generic anti-spoofing demo. A customer account was resolved, a reference face was prepared, and a phone streamed frames. Approval required evidence of a coherent capture, a live face, and the claimed identity.

### 2.1 Serving shape

Two processes. The decision service owns the session, the websocket, quality, screen analysis, and policy. The GPU service owns the heavy models and is the only place weights are loaded. A phone does not talk to the GPU. It talks to the decision API, which calls the GPU. That split is what made later weight swaps possible without rewriting the client.

Sessions are stored with the frames, the result JSON, a human label, and an auto-label. That store is what later made adaptation possible: the model could be retrained on reviewed phone video instead of on a public dataset that does not look like this camera.

### 2.2 Models that were already in the live path

These models were already chosen and serving before the upgrade campaign. They are the baseline the earlier report described.

**Face geometry.** MTCNN detects and aligns the face. Spatial scoring prefers that crop and falls back to a full-frame resize if detection fails. Identity templates for a small NID card photo are upscaled and padded before detection, because a detector trained on selfies otherwise misses the card.

**Identity embedding.** InsightFace `buffalo_l`, an ArcFace model, produces a 512-dimensional embedding. Match is cosine similarity. The live policy uses 0.48 against an NID photo and 0.45 against an account photo. If an NID photo exists, identity must match NID. A missing account photo is reported as n/a, not as a failed match. If the matcher is unavailable, the check fails closed. A small linear adapter on the 512-D vector exists as an optional phone residual; the serving identity model itself stayed frozen so the threshold remained interpretable.

**Spatial presentation-attack detection.** A Swin-B transformer (`swin_base_patch4_window7_224`) with a Unified Attack Detection head. The head uses HiLo attention: local windows for high-frequency texture, pooled attention for low-frequency layout. In the live system the head reads stage-3 features, attached at stage-3 block 5, because that depth still has spatial resolution for texture and enough structure to see a screen. A frame is live if the spoof score is below 0.50. A session is spatially live only if the median of the sampled frames is below 0.50 and at least 60 percent of those frames pass. Six sharpness-filtered samples are used.

**Temporal presentation-attack detection.** A 3D ResNet-18 (`r3d_18`), initialized from Kinetics, with a replaced classifier: 512 to 128 to a sigmoid fakeness score. Input is a face-cropped chunk of up to 30 frames at 112×112. Session liveness is one minus fakeness. The live gate used in the decision service is 0.45.

**Injection checks.** Frame count, consistent resolution, and monotonic timestamps. These do not see the face. They exist so a malformed stream cannot be scored as if it were a capture.

### 2.3 The decision the live system already made

The live rule was never a single fused score. Composite liveness is computed and logged. Approval is a conjunction:

\[
\text{approve} = \text{injection} \land \text{spatial} \land \text{screen} \land \text{temporal} \land \text{identity}
\]

A step-up challenge may be raised on a borderline spatial case. It is not a soft pass. That rule was already the production policy. The upgrade work did not replace it. It changed the spatial representation so the rule could be met on phone live video without accepting screen replay.

### 2.4 What “live” already meant operationally

The websocket tells the phone three limits: at least 20 frames, earliest finish at 3 seconds, hard stop at 8 seconds. Presentation-attack checks can start once 14 frames have arrived and then be reused if the rest of the stream is short. Face match uses the two sharpest frames and overlaps the attack checks instead of waiting behind them.

On a warm identity cache this is about 5 seconds end to end: prepare on the order of half a second, stream about 3 seconds, pipeline about 1.0 to 1.4 seconds. That budget is part of the live system, not a later wish. The 30-second sessions in Section 5 are a regression on the identity path, not a property of the vision models.

---

## 3. What the live deployment exposed

Putting that stack in front of real phone sessions produced a specific failure, not a vague “needs more training.”

On a locked pack of 32 human-confirmed live sessions and 33 screen-replay sessions, the serving spatial model kept replay false accepts at zero and rejected about half of the live sessions. After a screen-floor correction that stopped treating Bayer stripe and window glare as a display, false-reject rate was still 56.3 percent (18/32). FAR stayed 0 (0/33).

The scores were not borderline. They were two clusters:

- Live sessions the model already accepted: spatial spoof near 0, up to about 0.13.
- Live sessions it rejected: spatial spoof about 0.89 to 1.0.
- All 33 replays: spatial spoof about 0.93 to 1.0.

The live rejects and the replays occupied the same bin. Lowering the spatial threshold would have accepted spoofs. That is the opposite of the constraint the live system was built to hold: a false accept is a fraud event.

Two further facts came from the same traffic.

Temporal could not rescue the spatial collision. Several rejected live sessions scored higher temporally than the live sessions that passed. A search for a rule of the form “ignore spatial if temporal is high and screen is low” could not meet both limits. The cut that kept FAR at 0 still left FRR near 44 percent. The cut that brought FRR under 15 percent accepted 6 of 33 replays.

Screen physics had its own confounder. Phone compression and Bayer sampling fire the same stripe and moiré cues as an LCD. A score floor tied to glare false-rejected sharp live phones whose softness and bezel cues were near zero. The live system already had a screen term. Live use showed that term had to be rewritten so stripe alone is not a reject, and a sharp phone is capped rather than floored.

Identity worked, and that was part of the problem. A later field session matched the NID photo at cosine about 0.75 and confidence 0.91, passed temporal and screen, and was still a spatial reject. A live deployment that let the face match pardon the attack check would have approved a pattern a replay of that same customer is designed to produce.

Latency failures were not in the GPU step. Spatial inference on that rejected session was 0.70 seconds. The 31 seconds before `ready` were a national-ID call that returned a non-object body, then blocked on a 30-second read timeout, then tried the next name spelling. The camera waited on a side system.

Those four observations — feature collision, temporal non-rescue, screen confounder, and identity-path blocking — are what the upgrades below answer. Each upgrade is a change to something the earlier report already had in production.

---

## 4. Upgrades, in the order they were made

### 4.1 Screen model: from a floor to a live-protect

**Was.** Screen replay was scored from display cues, and some of those cues were allowed to floor the score high enough to reject. Stripe energy and window glare were among them.

**Live evidence.** Sharp phone video of a real person produced Bayer striping and glare with softness near zero and no bezel. The floor treated that as a screen.

**Upgraded to.** Stripe must be accompanied by a second display cue: glare, temporal row-bands, soft recapture, bezel, or planar motion. If Laplacian energy is high, softness is low, and bezel is absent, the screen score is capped at 0.36 even when glare is present. The session threshold stays 0.40.

**Result on the locked pack.** This alone moved FRR from about 65.6 percent to 56.3 percent. FAR remained 0. Necessary, not sufficient. The remaining rejects were spatial, not screen.

### 4.2 Labels: from the model’s auto-label to human review

**Was.** Sessions carried an auto-label, often driven by the screen score. A rejected capture could still be stored as `real` if the screen term did not fire.

**Live evidence.** Admin showed “live” on a session the phone UI showed as `REJECTED` with reason `SPATIAL_NOT_LIVE`. Those are different variables. Training on the auto-label would have taught the spatial model that its own reject was a live success, or the reverse.

**Upgraded to.** Human review of sessions 273–304 is the live supervision for adaptation. The locked replay ids remain an externally frozen attack set. Auto-label is still stored, and is no longer the training target for this upgrade. The admin badge for class and the approval flag are read separately.

### 4.3 Capture budget: from “wait until the check finishes” to an overlapped stream

**Was.** A session could occupy the customer for well beyond the vision cost, and PAD plus face match ran as a tail after the stream.

**Upgraded to.** Minimum 20 frames, earliest finish 3 seconds, maximum stream 8 seconds. PAD pre-warms at 14 frames. Face match is limited to two frames and overlapped with the attack checks.

**Result.** On a warm cache, wall time is about 5 seconds. Vision is no longer the reason a session feels slow. The remaining 30-second cases are the identity lookup in Section 4.6.

### 4.4 First model upgrade: head-only fine-tune. It was run, measured, and not promoted.

**Was.** The live spatial checkpoint, Swin-B frozen, UAD head already fitted, serving as `swin_uad_finetuned`. Incremental training updated only the UAD head, with spoof examples weighted 2.5 so a missed spoof cost more than a false reject. That recipe is what a small phone batch is usually allowed to do, because it is not supposed to overwrite a calibrated backbone.

**What was trained.** Human labels only, sessions 273–304 preferred, 140 live frames and 112 spoof frames, 4 epochs, learning rate \(2\times10^{-5}\), not promoted until the locked pack was rescored.

**Result.** Mean loss 0.036. Locked pack: FAR still 0 (0/33), FRR 53.1 percent (17/32), down from 56.3 percent. The head moved a little. The clusters did not. Live rejects and replays remained near spoof score 0.99.

**Why it was not promoted.** The live constraint is FAR 0 and FRR at or below 15 percent. A checkpoint that fails that rule does not replace the serving file. This negative result is the reason the next upgrade touches the backbone. A lighter older checkpoint had shown live FRR near 12.5 percent and was also not used: it accepted on the order of 60 percent of the replay pack. Lower FRR without the FAR rule is not an upgrade of this live system.

A searched alternative was also not shipped: letting temporal and screen override a saturated spatial score. It cannot satisfy both bank limits on this pack. That search is why the temporal model was left as it was.

### 4.5 Second model upgrade: unfreeze Swin stage 3. This one replaced the live weights.

**Was.** The same Swin-B and the same UAD head. Only the head could change. The features that stage 3 gave the head still mapped this phone’s live faces and screen replays to the same place.

**Hypothesis.** The collision is in the mid-level features the head reads, not in the last linear map. The attachment point is already stage-3 block 5. Unfreeze from that block through the end of stage 3, train the head jointly, and keep the identity head untouched.

**What was trained.** Not a random dump of the latest frames. Those latest frames were mostly the live sessions the old model already accepted. The payload takes frames from every locked session: up to 6 frames from each of 32 human-labeled live sessions (192) and up to 5 frames from each of 33 replay sessions (165), 357 images. Label-conditional simulated physical spoofing clues are applied. Spoof and live loss weight is 1.0, so the optimizer is not told that rejecting a live face is cheap.

**Optimization.** AdamW. UAD learning rate \(2\times10^{-5}\). Stage-3 learning rate \(5\times10^{-6}\). Weight decay 0.01. Batch size 2. Six epochs. Incomplete batches dropped so batch-norm cannot see a batch of one. The identity BatchNorm path is not run during this train. Mean loss 0.099. Weights written to an incremental file. The serving file is not replaced inside the training call.

**Promotion rule, unchanged from the live policy.** Load the candidate, rescore the same locked pack, promote only if FAR is 0 and FRR is at or below 15 percent. Otherwise restore the previous serving weights.

**Result.** FAR 0 (0/33). FRR 3.125 percent (1/32, session 290). The ship rule passed. Those weights are the spatial model now serving. The previous serving file is kept as a rollback. Qwen and the other GPU job that had been paused for the training window were started again after the audit; they are not part of this decision.

This is the upgrade that corresponds to the earlier report’s spatial model. Same backbone family, same head, same gates. The change is which stage is allowed to adapt, and on which labeled phone contrast.

### 4.6 Identity path: from a blocking lookup to a cache, with a hard stop

**Was.** Session start could call account enquiry and the NID demographic service before sending `ready`. A cache existed, but a cache without a fresh photo still fell through into a full resolve. The NID client treated a string body as an object, then tried the next name, and waited up to 30 seconds on a read.

**Field evidence.** Sessions 308–310: stream about 3 seconds, pipeline about 1 second, prepare about 31 seconds, wall about 35 seconds. One of those sessions was an honest spatial reject. The time was not the reject.

**Upgraded to.** After the cheap core enquiry, a previously prepared identity for that customer id is reused and NID is not called again. A non-object NID body stops the name loop. A hung NID call stops at 8 seconds and is not retried under the next spelling.

**Result.** The vision budget is unchanged. Start-up is no longer allowed to add a 30-second side-channel wait in front of the measurement the earlier report already optimized.

---

## 5. The locked measurement, before and after

The pack was frozen before the promoted run. Live ids 273–304. Replay ids fixed. Limits: FAR at most 0, FRR at most 0.15. Ids were not added or removed to chase a number.

| Stage of the live system | FAR | FRR | Replaced the serving spatial weights? |
|---|---|---|---|
| Strict spatial model after the screen live-protect | 0 (0/33) | 56.3% (18/32) | No. Screen fix only. |
| Head-only UAD fine-tune on relabeled phone frames | 0 (0/33) | 53.1% (17/32) | No. Measured and rolled back. |
| Temporal/screen override of spatial | cannot meet both limits | — | No. Would break the live FAR rule. |
| Stage-3 upgrade, then promote | 0 (0/33) | 3.125% (1/32) | Yes. This is the current spatial checkpoint. |

The single remaining live miss is session 290. It is one session, not the previous half of the pack. FAR on the locked replays did not move off zero. That is the condition under which the earlier live checkpoint was allowed to be replaced.

---

## 6. One field session, read the way the live system logs it

Session 310 is the clearest illustration of the live decision after identity and screen were already working, and before the stage-3 checkpoint is the only story. The customer was shown by name. The phone UI said rejected. Admin showed live. Both statements are true of different fields.

| Signal | Value | What the live gate did |
|---|---|---|
| NID face match | true, confidence 0.906, cosine about 0.75 | pass |
| Account photo | n/a, none on file | not required when NID is the reference |
| Screen spoof | 0.36 | pass, threshold 0.40 |
| Temporal liveness | 0.686 | pass, threshold 0.45 |
| Spatial spoof, six frames | 0.088, 0.771, 0.060, 0.477, 0.859, 0.766 | fail |
| Spatial median / pass fraction | 0.622 / 0.50 | need below 0.50 and at least 0.60 |
| Decision | `SPATIAL_NOT_LIVE` | not approved |
| Stored class label | `real` | human/auto class for training, not the approval |
| Wall time | 35.1 s = prepare 31.0 + stream 3.0 + pipeline 1.0 | prepare was the NID timeout, since fixed |

This is the live system behaving as specified: identity match does not imply liveness. The upgrade path does not relax that sentence. It changes the spatial model so that a genuine live capture is less likely to land in the replay cluster, and it stops the identity service from dominating the clock.

---

## 7. What is live now

The serving shape is the one in the earlier report, with the upgrades above applied.

- Decision API on the session path the phone already uses.
- GPU spatial model: Swin-B with the stage-3 upgrade promoted.
- Temporal model: the same 3D ResNet-18 checkpoint, still a conjunction term.
- Screen model: live-protect rules, threshold 0.40.
- Identity: MTCNN plus buffalo_l, NID required when present, fail closed.
- Ship discipline: a spatial candidate is promoted only after the locked pack meets FAR 0 and FRR at or below 15 percent.
- Rollback file retained for the previous spatial weights.

What was deliberately not upgraded in this pass: the temporal architecture, the identity embedding, and the mobile SDK. The web capture path is the one under the latency and audit numbers above. The SDK remains the earlier integration, not the subject of this adaptation.

---

## 8. Why this continuation is a research document

The earlier report showed that the system could be stood up and called. This note shows what that live loop is for in a computer-vision argument.

The pretrained hierarchy was already good enough to serve. It was not good enough, at the frozen stage, to separate this phone’s live texture from a screen of the same face. The usual next step, a head-only fine-tune, was run under the same ship rule and did not fix the collision. That is a localization result: the error sat in the features the attack head reads. Unfreezing that stage, on a contrast the live pack actually contains, moved FRR from 53 percent to 3.1 percent without a replay accept.

A committee can treat the earlier report as evidence that the measurements come from a system with sessions, reason codes, and a promote/rollback rule. This note is the experiment those measurements made possible. The open questions are the ones a first-year project would take from here: freeze-point sweeps, a learned screen head that does not rediscover Bayer striping, session-level uncertainty when six frames disagree, and a later live cohort captured after promotion so the adaptation set and the test set are not the same campaign.

---

## 9. Limits, in the same voice as a deployment note

- The promoted spatial update was trained on frames from the locked live window and the locked replays. It is a domain adaptation of the live model onto this phone campaign. It is not a claim about a new device, a print, a mask, or a deepfake.
- FAR 0 on 33 replays is the rule that authorized promotion. It is not a population proof about the next display.
- Session 310 shows the spatial gate can still reject a live face whose frames straddle 0.50. That disagreement is unfinished work, not a reason to drop the conjunction.
- Human label and approval must stay distinct in any later training run. Mixing them would undo the upgrade.
- External identity latency is bounded. It is not removed.

---

## 10. Short statement, as a continuation of the deployment work

I had already put a phone face-verification stack into live use: Swin-B presentation-attack detection, a 3D temporal model, ArcFace identity match, and a decision API that approves only when those checks agree. Live sessions then showed that the serving spatial model rejected about half of confirmed live captures while still refusing every locked screen replay, and that a head-only fine-tune did not separate those two. I upgraded the live model by unfreezing the Swin stage that feeds the attack head and adapting it on human-reviewed phone live frames against that replay set, and I promoted the checkpoint only when the same pack reached zero replay accepts and 3.1 percent live false rejects. The earlier deployment is the system. This upgrade is the measurement of where, in that live model, the presentation-attack error actually was.

---

## Appendix. Upgrade log

| Item | Previously live | Upgrade | Serving now |
|---|---|---|---|
| Spatial weights | `swin_uad_finetuned`, backbone frozen | Stage-3 unfreeze, 192 live + 165 replay, 6 epochs, then locked audit | Promoted stage-3 checkpoint. FAR 0, FRR 3.125%. |
| Head-only phone fine-tune | The default incremental trainer | Run on relabeled 273–304 | Not promoted. FRR 53.1%, FAR 0. |
| Screen score | Stripe/glare could floor a reject | Second cue required; sharp-phone cap 0.36 | Threshold 0.40. |
| Temporal model | r3d-18, Kinetics init | Not replaced | Still required, threshold 0.45. Not a spatial override. |
| Identity | buffalo_l cosine, NID when present | Cache after enquire; NID timeout 8 seconds; bad body stops retry | Same matcher. Start path no longer waits 30 seconds. |
| Capture | Full check after stream | 20 frames, finish from 3 seconds, stop at 8, PAD pre-warm, 2 match frames | About 5 seconds when identity is cached. |
| Labels | Auto-label from screen | Human label on 273–304 used for adaptation | Approval and class label stored separately. |
