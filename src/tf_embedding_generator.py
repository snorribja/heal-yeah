import subprocess
from pathlib import Path


class TFEmbeddingGenerator:
    def __init__(self, executable, checkpoint_path, device="cuda", batch_size=1):
        self.executable = Path(executable)
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.batch_size = batch_size

    def generate(self, data_file, output_dir):
        data_file = Path(data_file)
        output_dir = Path(output_dir)

        if not data_file.is_file():
            raise FileNotFoundError(f"Input file not found: {data_file}")

        subprocess.run(
            [
                str(self.executable),
                "inference",
                "--checkpoint-path", str(self.checkpoint_path),
                "--data-file", str(data_file),
                "--output-path", str(output_dir),
                "--device", self.device,
                "--batch-size", str(self.batch_size),
            ],
            check=True,
        )

        return output_dir / "embeddings.h5ad"