# Rolling-generator replay on GPT-2 Large

Run from the repository root with the [Large matrix inputs](README.md) set and the previous Large export available.

~~~bash
export CL_LARGE_MATRIX=/path/to/large-matrix-run
bash experiments/run30/gpu_replay/full_large/replay_feedback.sh
~~~

The script creates a run directory and starts a twelve-hour deadline before calibration. It uses the training snapshot, pretrained Large weights, CL-08 GPT-2-Medium selection, and a previous Large run. The preflight needs the prior `original-s0-real-replay/final` export and its result. [Protocol settings](feedback-protocol.json) specify the learning rate, resource ceiling, and analysis rule.

Each student starts from the same pretrained Large and receives 40 full-weight updates at a learning rate of 3e-5. A phase contains eight updates. Each update uses eight current real windows and a ninth window from the causal replay reservoir. Real replay uses the archived text. Fixed and rolling replay complete the same 16-token prefix with 49 sampled tokens, using top-40 sampling and the same sampling seed for each paired source. The fixed generator is the original Large. The rolling generator is the student at the start of the phase, frozen until the next boundary. We measure all three arms on two paired seeds and two orders of the same five blocks.

The primary comparison is the rolling minus fixed difference in mean NLL on five held-out domains outside the stream. Phase one must match. Evidence for cumulative harm requires both a positive final difference and a positive five-phase slope in each of the four paired cases. The report also writes per-domain changes relative to the pretrained model, full-vocabulary KL on fixed contexts, and learning on the current domain. Positive changes in held-out NLL mean worse predictive quality.

The Docker guard locks the node, checks aggregate CPU, RAM, GPU utilization and GPU power, and monitors VRAM and temperature on participating cards. Its 85% node ceiling is specific to this experiment. At 80 °C it requests cooldown, at 77 °C it resumes and at 85 °C it stops. It stores measurements about every two seconds. The earlier guard mode keeps its original limits.

The runner retains one full export per case and verifies that it reloads on CPU. For an interrupted run, keep the same output directory, protocol and original deadline. Preserve each unfinished case by moving it to a separate diagnostic directory, retain the previous attempt's status and console logs, then invoke the matrix guard with the recorded deadline. Completed cases are validated and skipped. A new invocation of the shell script starts a fresh experiment.
