'use strict';
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {fixture, harness} = require('./web_frontend_harness.cjs');

test('pretraining results show censored completion quantiles and clear the comparison for a healthy run', () => {
  const h = harness(fixture());
  const projection = {reliability: {completed: 5, trials: 6, wall_s_p50: 42, wall_s_p95: null,
    net_tokens_s_p50: 500, rollback_tokens_p50: 128, lost_card_hours_p50: 2.5}};
  const result = {metrics: {training_accounting: {status: 'complete'},
    training_task: {kind: 'pretrain', budget_projection: projection}}};
  h.call('renderTrainingAccounting', result);
  const table = h.node('training-accounting-tables');
  assert.match(table.textContent, /5 \/ 6/);
  assert.match(table.textContent, /超出观测窗口/);
  delete projection.reliability;
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(table.textContent, /超出观测窗口/);
});

test('recovery latency distinguishes elapsed durations, observed zero, incomplete and inapplicable phases', () => {
  const h = harness(fixture()), host = h.node('training-accounting-tables');
  const projection = {reliability:{completed:1, trials:1, global_stall_s_p50:0}, recovery_incidents:[
    {at_s:2, fault:'loss', control_plane_s:5e-6, data_plane_s:15e-6, recovery_overlap_s:2e-6,
      recovery_total_s:18e-6, training_runnable_at_s:2, first_commit_at_s:2.00006},
    {at_s:3, fault:'redo', control_plane_s:0, data_plane_s:null, recovery_overlap_s:null,
      recovery_total_s:null, training_runnable_at_s:null, first_commit_at_s:null},
    {at_s:4, fault:'slow', training_runnable_at_s:4, first_commit_at_s:4.5}
  ]};
  const result = {metrics:{training_accounting:{status:'complete'},
    training_task:{kind:'pretrain',budget_projection:projection}}};
  h.call('renderTrainingAccounting', result);
  const [wall, latency] = host.querySelectorAll('table');
  assert.match(wall.textContent, /P50 作业全停/);
  const rows = table => table.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent));
  assert.equal(rows(wall)[0][3], '0 s');
  assert.deepEqual(rows(latency), [
    ['1','loss','2 s','5 μs','15 μs','2 μs','18 μs','0 s','60 μs'],
    ['2','redo','3 s','0 s','未观测','未观测','未观测','未观测','未观测'],
    ['3','slow','4 s','—','—','—','—','0 s','500 ms']]);
  projection.operator_recovery = {by_phase:{}, event_count:0};
  h.call('renderTrainingAccounting', result);
  assert.match(host.textContent, /控制面与数据面恢复时延.*算子级故障恢复/);
  projection.recovery_incidents = [];
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /恢复总时延/);
});

test('planned control details preserve fault numbers, missing phases, zeroes and the ten-incident cap', () => {
  const h = harness(fixture()), host = h.node('training-accounting-tables');
  const incidents = Array.from({length:11}, (_, i) => ({at_s:i, fault:'loss'}));
  incidents[1].control_detail = {detection_s:1, queue_s:0, dispatch_s:0.001, membership_s:2e-6,
    rebuild_s:0.000003, participants:2048, launch_waves:0, group_count:3};
  incidents[10].control_detail = {participants:4096};
  h.call('renderRecoveryLatency', host, incidents);
  const [, details] = host.querySelectorAll('table');
  assert.match(host.textContent, /控制面阶段明细（计划耗时）/);
  assert.deepEqual(details.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent)),
    [['2','1 s','0 s','1 ms','—','2 μs','—','3 μs','2,048','0','3']]);
  host.replaceChildren();
  delete incidents[1].control_detail;
  h.call('renderRecoveryLatency', host, incidents);
  assert.doesNotMatch(host.textContent, /控制面阶段明细/);
});

test('HCCL projection shows planned times and observed stage completions relative to the fault', () => {
  const h = harness(fixture()), host = h.node('training-accounting-tables');
  const hccl = {path:'rank_table_snapshot', world_size:2048, recovering_ranks:1, subcomm_count:3,
    transport_pairs:6, max_subcomms:3, max_peers:6, transport_batches:3, stages:[
      {name:'snapshot_parse', duration_s:2e-6, completed_at_s:3.000006},
      {name:'wait_ready', duration_s:3e-6, completed_at_s:null}]};
  const projection = {recovery_incidents:[{at_s:1, fault:'slow'},
    {at_s:3, fault:'loss', control_detail:{rebuild_s:5e-6, hccl}}]};
  const result = {metrics:{training_accounting:{status:'complete'},
    training_task:{kind:'pretrain',budget_projection:projection}}};
  h.call('renderTrainingAccounting', result);
  const [,, plans, stages] = host.querySelectorAll('table');
  const rows = table => table.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent));
  assert.deepEqual(rows(plans), [['2','从快照恢复','2,048','1','3','6','3','6','3']]);
  assert.deepEqual(rows(stages), [['2','解析快照','2 μs','6 μs'],['2','等待通信域就绪','3 μs','未观测']]);
  delete projection.recovery_incidents[1].control_detail.hccl;
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /HCCL 通信域重建/);
});

test('operator recovery uses first-trial counters and sub-second times, then clears them for a legacy run', () => {
  const h = harness(fixture());
  const work = {npu_flops:4300800, hbm_bytes:1028374.0501, host_dram_bytes:719488,
    network_payload_bytes:5195.025067, network_physical_bytes:20780.10027, h2d_bytes:719488, d2h_bytes:0};
  const projection = {
    reliability: {completed:2, trials:2, wall_s_p50:0.003049735, wall_s_p95:0.003049735, lost_card_hours_p50:0.000000204},
    operator_recovery: {event_count:405, truncated:false, extra_work:work, baseline_wall_s:0.00289451,
      extra_wall_s:0.000155225882, by_phase:{
        restore:{...work, duration_s:0.000015225882},
        disrupted:{...work, duration_s:0.000726514433},
      }},
  };
  const result = {metrics:{training_accounting:{status:'complete'}, training_task:{kind:'pretrain',budget_projection:projection}}};
  h.call('renderTrainingAccounting', result);
  const host = h.node('training-accounting-tables');
  const [wall, events] = host.querySelectorAll('table');
  assert.match(wall.textContent, /3\.05 ms/);
  assert.match(wall.textContent, /0\.000000204/);
  const rows = events.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent));
  assert.deepEqual(rows[0].slice(0, 2), ['状态读回', '15.225882']);
  assert.deepEqual(rows[1].slice(0, 2), ['受降速影响的步', '726.514433']);
  assert.deepEqual(rows[2], ['硬故障额外工作量', '—', '4,300,800', '1,028,374.05', '719,488',
    '5,195.025', '20,780.1', '719,488', '0']);
  assert.match(host.textContent, /无故障基准工期为 2\.895 ms。工期增加 155\.226 μs/);
  assert.match(host.textContent, /405 个事件.*training_recovery_events\.csv/);
  assert.doesNotMatch(host.textContent, /逐事件明细已截断/);
  delete projection.operator_recovery;
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /算子级故障恢复|training_recovery_events\.csv/);
});

test('aborted checkpoint, truncated trace and unfinished recovery remain explicit in the UI', () => {
  const h = harness(fixture());
  const recovery = {by_phase:{aborted_checkpoint:{duration_s:1e-6,d2h_bytes:64}}, extra_work:{d2h_bytes:64},
    event_count:6, truncated:true, baseline_wall_s:8e-6, extra_wall_s:null};
  h.call('renderTrainingAccounting', {metrics:{training_accounting:{status:'complete'},
    training_task:{kind:'pretrain',budget_projection:{operator_recovery:recovery}}}});
  const host = h.node('training-accounting-tables');
  assert.match(host.textContent, /中断的检查点保存/);
  assert.match(host.textContent, /无故障基准工期为 8 μs。观测窗口内未完成训练/);
  assert.match(host.textContent, /逐事件明细已截断/);
  assert.doesNotMatch(host.textContent, /工期增加|工期减少/);
});

test('reroute view separates backup traffic from net work changes and ranks links across the whole window', () => {
  const h = harness(fixture()), host = h.node('training-accounting-tables');
  const links = Object.fromEntries(Array.from({length:11}, (_, i) => ['edge-' + i, i * 1024]));
  const recovery = {by_phase:{}, extra_work:{network_payload_bytes:0}, event_count:150, truncated:true,
    baseline_wall_s:0.00072, extra_wall_s:-0.000002,
    network_recovery:{interrupted_flows:1, rerouted_flows:2, rerouted_payload_bytes:1536, retransmitted_bytes:64,
      retained_work_delta:{network_payload_bytes:64, network_physical_bytes:-512}, link_bytes:links}};
  const result = {metrics:{training_accounting:{status:'complete'},
    training_task:{kind:'pretrain', budget_projection:{operator_recovery:recovery}}}};
  h.call('renderTrainingAccounting', result);
  const [work, traffic, top] = host.querySelectorAll('table');
  const rows = table => table.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent));
  assert.equal(rows(work)[0][0], '硬故障额外工作量');
  assert.equal(rows(work)[1][0], '保留步改道净增量');
  assert.deepEqual(rows(work)[1].slice(5,7), ['64', '-512']);
  assert.deepEqual(rows(traffic), [['1','2','1,536','64']]);
  assert.equal(rows(top).length, 10);
  assert.deepEqual(rows(top)[0], ['edge-10','10,240']);
  assert.match(host.textContent, /工期减少 2 μs/);
  assert.match(host.textContent, /明细截断不影响累计值/);
  delete recovery.network_recovery;
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /改道净增量|备路发送|edge-10/);
});

test('bucket recovery distinguishes snapshot cost, retry traffic, overlap and per-incident timing', () => {
  const h = harness(fixture()), host = h.node('training-accounting-tables');
  const recovery = {
    by_phase:{bucket_retry:{duration_s:55e-6, npu_flops:8000}}, extra_work:{network_payload_bytes:0},
    event_count:250, truncated:true, baseline_wall_s:45.1e-6, extra_wall_s:9.9e-6,
    bucket_recovery:{unprotected_step_s:45e-6, protected_step_s:45.1e-6, snapshot_bytes_per_step:1116672,
      peak_snapshot_bytes_per_rank:139648, retry_count:2, committed_retries:1, fallback_count:1,
      snapshot_bytes:2233344, restore_bytes:512, aborted_payload_bytes:512, retry_payload_bytes:4096,
      overlap_compute_s:3.5e-6, retained_work_delta:{npu_flops:0,hbm_bytes:2048,network_payload_bytes:512}},
    bucket_incidents:[{at_s:0}, {at_s:1e-6, gradient_bucket:'l1.g1', bucket_restored_at_s:3e-6, bucket_commit_at_s:7e-6},
      {at_s:8e-6, gradient_bucket:'l0', bucket_commit_at_s:null}, {at_s:9e-6, fallback_reason:'no_active_bucket'}]
  };
  const result = {metrics:{training_accounting:{status:'complete'},
    training_task:{kind:'pretrain',budget_projection:{operator_recovery:recovery}}}};
  h.call('renderTrainingAccounting', result);
  const [work, protection, overlap, bytes, incidents] = host.querySelectorAll('table');
  const rows = table => table.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent));
  assert.deepEqual(rows(work)[0].slice(0,3), ['完成局部重试的整步','55','8,000']);
  assert.deepEqual(rows(work)[2].slice(0,4), ['保留步梯度桶净增量','—','0','2,048']);
  assert.deepEqual(rows(protection), [['45','45.1','0.1','1,116,672','139,648']]);
  assert.deepEqual(rows(overlap), [['2','1','1','3.5']]);
  assert.deepEqual(rows(bytes), [['2,233,344','512','512','4,096']]);
  assert.deepEqual(rows(incidents), [['2','l1.g1','2','6','—'],['3','l0','未观测','未观测','—'],
    ['4','—','未观测','未观测','no_active_bucket']]);
  assert.match(host.textContent, /多卡同时计算只计一次/);
  recovery.by_phase = {};
  delete recovery.bucket_recovery;
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /梯度桶|局部重试|no_active_bucket/);
});

test('replica view shows physical sources, partial milestones and the cost of the mirrored input', () => {
  const h = harness(fixture()), host = h.node('training-accounting-tables');
  const replica = {unprotected_step_s:55e-6, protected_step_s:60e-6, mirror_bytes_per_step:8192,
    peak_mirror_bytes_per_rank:2048, peer_restarts:1, host_fallbacks:1, expert_replays:1,
    mirror_bytes:16384, dense_state_bytes:12000, expert_state_bytes:20000, weight_bytes:4000, optimizer_bytes:28000,
    context_return_bytes:1024, aborted_flops:4000, replayed_flops:6000, retained_work_delta:{npu_flops:4000}};
  const recovery = {by_phase:{replica_restore:{duration_s:6e-6}, expert_replay:{duration_s:80e-6}},
    extra_work:{npu_flops:0}, replica_recovery:replica, event_count:200, truncated:true,
    baseline_wall_s:60e-6, extra_wall_s:null, replica_incidents:[
      {at_s:0, effect:'step_retry', fallback_reason:'no_active_bucket'},
      {at_s:1e-6, target:0, effect:'replica_restart', donors:{dense:5, expert:4}, state_loaded_at_s:7e-6},
      {at_s:2e-6, target:1, effect:'expert_replay', donors:{dense:0, expert:3},
        state_loaded_at_s:8e-6, expert_done_at_s:5e-6, rejoined_at_s:null},
      {at_s:9e-6, target:2, effect:'process_restart', fallback_reason:'no_peer'}]};
  const result = {metrics:{training_accounting:{status:'complete'},
    training_task:{kind:'pretrain', budget_projection:{operator_recovery:recovery}}}};
  h.call('renderTrainingAccounting', result);
  const [work, counts, states, protection, actual, events] = host.querySelectorAll('table');
  const rows = table => table.querySelector('tbody').children.map(tr => tr.children.map(td => td.textContent));
  assert.deepEqual(rows(work).map(r => r[0]), ['独立副本迁移','含专家补算的整步','硬故障额外工作量','保留步专家恢复净增量']);
  assert.equal(rows(work)[3][2], '4,000');
  assert.deepEqual(rows(counts), [['1','1','1']]);
  assert.deepEqual(rows(states), [['12,000','20,000','4,000','28,000']]);
  assert.deepEqual(rows(protection), [['55','60','5','8,192','2,048']]);
  assert.deepEqual(rows(actual), [['16,384','1,024','4,000','6,000']]);
  assert.deepEqual(rows(events), [
    ['2','0','副本迁移','5','4','6','—','—','—'],
    ['3','1','专家补算','0','3','6','3','未观测','—'],
    ['4','2','Host 读回','—','—','未观测','—','—','no_peer']]);
  Object.assign(replica, {mirror_bytes_per_step:0, expert_replays:0});
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /无镜像步时|保留步专家恢复净增量/);
  delete recovery.replica_recovery;
  recovery.by_phase = {};
  h.call('renderTrainingAccounting', result);
  assert.doesNotMatch(host.textContent, /副本迁移|专家补算|no_peer/);
});

test('training report shows the job chart and exact record and clears both on job change', () => {
  const h = harness(fixture());
  Object.assign(h.context.location, {origin:'http://localhost:8090', href:'http://localhost:8090/'});
  const files = ['training_breakdown.svg', 'training_summary.json'];
  h.call('renderTrainingSummary', {artifacts:files.map(name => ({name, url:'/api/jobs/1/artifacts/'+name}))});
  const panel = h.node('training-summary-panel'), chart = h.node('training-summary-chart');
  assert.equal(panel.hidden, false);
  assert.equal(chart.children[0].src, 'http://localhost:8090/api/jobs/1/artifacts/training_breakdown.svg');
  assert.equal(chart.children[1].download, files[1]);
  h.call('renderTrainingSummary', {artifacts:[]});
  assert.equal(panel.hidden, true);
  assert.equal(chart.children.length, 0);
});

test('RL preview separates generation, scoring and update roles including pending feature input', () => {
  const config = fixture();
  Object.assign(config.workload, {scenario:'training', training_steps:2, gradient_accumulation:2});
  config.features = {training_task:{kind:'rl', rl:{algorithm:'ppo', prompts_per_step:2, samples_per_prompt:4,
    rollout_batch_size:4, update_epochs:3, old_log_probs:'recompute', reference_policy:true, reward:'model'}}};
  const h = harness(config), plan = h.call('buildExecutionPlan', config);
  assert.deepEqual(Array.from(plan.steps, row => row.key), ['rollout','old-log-probs','reference','reward','value','advantage','actor-update','critic-update']);
  assert.equal(plan.facts.find(row => row[0] === '训练循环')[1], '2 次 RL 迭代');
  config.features.training_task.rl.algorithm = 'grpo';
  config.features.training_task.rl.reference_policy = false;
  config.features.training_task.rl.old_log_probs = 'rollout';
  const simplified = h.call('buildExecutionPlan', config);
  assert.deepEqual(Array.from(simplified.steps, row => row.key), ['rollout','reward','advantage','actor-update']);
});

test('DPO online reference disappears when precomputed while paired actor loss stays', () => {
  const config = fixture();
  Object.assign(config.workload, {scenario:'training', training_steps:1, gradient_accumulation:1,
    training:{kind:'dpo', data:{batching:'packed'}, dpo:{reference_log_probs:'online'}}});
  const h = harness(config), first = h.call('buildExecutionPlan', config);
  assert.ok(first.steps.some(row => row.key === 'reference'));
  assert.ok(first.steps.some(row => row.key === 'loss'));
  config.workload.training.dpo.reference_log_probs = 'precomputed';
  const cached = h.call('buildExecutionPlan', config);
  assert.ok(!cached.steps.some(row => row.key === 'reference'));
  assert.match(cached.steps.find(row => row.key === 'forward').detail, /chosen\/rejected/);
});
