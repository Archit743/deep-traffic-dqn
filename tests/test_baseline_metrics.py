from traffic_rl.baselines import FixedTimerController
from traffic_rl.envs import TrafficEnv, TrafficEnvConfig
from traffic_rl.evaluation import MetricsCollector


def test_fixed_timer_and_metrics_run_on_environment():
    env = TrafficEnv(TrafficEnvConfig(episode_length_seconds=30))
    controller = FixedTimerController()
    collector = MetricsCollector()
    env.reset(seed=5)

    truncated = False
    while not truncated:
        action = controller.select_action(env.elapsed_seconds)
        _, reward, _, truncated, info = env.step(action)
        collector.record(action, reward, info)

    summary = collector.summary()

    assert summary["steps"] > 0
    assert summary["throughput"] >= 0
    assert summary["max_queue_length"] >= 0

