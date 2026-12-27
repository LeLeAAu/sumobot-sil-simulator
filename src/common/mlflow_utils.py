import os
import mlflow
import yaml

class MLflowManager:
    def __init__(self, experiment_name="Mino_Sumo"):
        """
        Khởi tạo MLflow Manager. 
        Mặc định tracking uri lưu tại thư mục ./mlruns.
        """
        mlflow.set_experiment(experiment_name)
        self.best_reward = float('-inf')

    def load_config(self, config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def start_run(self, run_name, config):
        mlflow.start_run(run_name=run_name)
        # Flatten config lồng nhau trước khi log để MLflow hiển thị đẹp trên UI
        flat_config = self._flatten_dict(config)
        mlflow.log_params(flat_config)

    def log_metrics(self, step, metrics):
        """
        Log các metric tính toán ở từng step.
        Chỉ nên dùng cho: actor_loss, critic_loss, entropy, learning_rate.
        """
        mlflow.log_metrics(metrics, step=step)

    def log_episode_metrics(self, episode, reward, length, extra_metrics=None):
        """
        Log metric ở cấp độ toàn trận (Episode).
        Đây là thước đo chuẩn xác nhất cho hiệu năng của agent.
        """
        metrics = {
            "episode_reward": reward,
            "episode_length": length
        }
        if extra_metrics:
            metrics.update(extra_metrics)
            
        mlflow.log_metrics(metrics, step=episode)

    def log_artifact(self, local_path, artifact_path=None):
        """
        Lưu trực tiếp một file (VD: file config, đồ thị ELO, video render) lên MLflow.
        """
        if os.path.exists(local_path):
            mlflow.log_artifact(local_path, artifact_path)
        else:
            print(f"[Cảnh báo] MLflow không tìm thấy artifact tại: {local_path}")

    def log_model_if_best(self, episode, reward, model_path):
        """
        Lưu Checkpoint thông minh: 
        Chỉ đẩy artifact lên MLflow nếu Reward/ELO phá kỷ lục (SOTA).
        Giúp tiết kiệm dung lượng lưu trữ đáng kể.
        """
        if reward > self.best_reward:
            print(f"🌟 Kỷ lục mới tại episode {episode}! Reward: {reward:.2f} (Cũ: {self.best_reward:.2f})")
            self.best_reward = reward
            
            # Lưu file pytorch (.pt) vào sub-folder 'best_models' trên server MLflow
            self.log_artifact(model_path, artifact_path="best_models")
            
            # Ghi nhận thêm metric để dễ dàng trace đường cong kỷ lục trên UI
            mlflow.log_metric("best_episode_reward", self.best_reward, step=episode)

    def end_run(self):
        mlflow.end_run()
        
    def _flatten_dict(self, d, parent_key='', sep='.'):
        """
        Hỗ trợ chuyển đổi Dict lồng nhau thành Dict 1 cấp.
        VD: {'motor': {'rpm': 260}} -> {'motor.rpm': 260}
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)