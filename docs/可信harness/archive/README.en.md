[English](README.en.md) | [简体中文](README.md)

# Archived designs: keep the evidence, do not treat them as current construction requirements

This directory keeps complete designs that the 2026-10-26 reasonableness review judged as "not enough traffic right now, or should not be built first."
Archiving is not deletion, and it is not approval to implement. The short page at the original path is the current decision; to restart, first meet the corresponding countable conditions, then re-review the archived content.

| Archive | Why it is not started now | Restart conditions |
| --- | --- | --- |
| [plan-02](plan-02-可证伪预测与效果实验.md) | Fix the pairing bug first; paired_required has no existing samples | After routing, there are real usable tips; separately determine the evaluation unit, budget, and authorization |
| [plan-04](plan-04-证据链与可信执行记录.md) | premise and trusted_record are both 0; an audit would produce an empty chain | A real premise or trusted_record=true appears; review a single chain first |
| [plan-05](plan-05-独立评审与反共识.md) | Human negative examples are 0, quorum has never been established, and automatic review may route the wrong object | Routing is fixed, proposal volume exceeds human capacity, and there are positive and negative human labels |
| [plan-07](plan-07-经验知识生命周期.md) | There are only a few entries now; entry_id/CAS mostly duplicates Git and would change the prompt fingerprint | Entries grow substantially, P1 has traffic, and the fingerprint scope and retraction semantics have been decided |
| [plan-08](plan-08-观测采纳成本与运营.md) | P1 traffic is low and the weekly report is nearly empty; S1 can only be inconclusive and has no legal follow-up decision | Render receipts and real traffic exist first; a new decision truly needs exploratory pairing results |
| [评分可信计算基-另纸](评分可信计算基-另纸.md) | A kernel-writing session can usually only write the workdir; the more direct path now is a small P2 patch | A new writable scoring path, a fence/remote boundary change, or the small patch is insufficient |
| [确认性效果实验-另纸](确认性效果实验-另纸.md) | There is currently no legal decision or calibration authorization that needs a confirmatory verdict | The evaluation unit, a real calibration source, coverage + power/MDE, budget, and reviewer are all determined |

Also: plan-03's v2 generation/policy digest/control_plane_change remains frozen; do not restart until the actual authorization lifecycle is more complex and the automatic-pause input is no longer constantly zero. plan-01's post-timing input-swap recheck is not archived; it has been promoted to the first batch.
