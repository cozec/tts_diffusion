from torch.utils.tensorboard import SummaryWriter
import os
import logging
from datetime import datetime

class Logger:
    def __init__(self, log_dir="logs/"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        
        current_time = datetime.now().strftime('%b%d_%H-%M-%S')
        self.run_dir = os.path.join(self.log_dir, current_time)
        self.writer = SummaryWriter(log_dir=self.run_dir)
        
        # Setup standard python logging
        self.logger = logging.getLogger("TTS_Diffusion")
        self.logger.setLevel(logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)
        
        # File handler
        fh = logging.FileHandler(os.path.join(self.run_dir, "train.log"))
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

    def info(self, msg):
        self.logger.info(msg)

    def log_scalar(self, tag, value, step):
        self.writer.add_scalar(tag, value, step)

    def log_audio(self, tag, audio, step, sr=22050):
        self.writer.add_audio(tag, audio, step, sample_rate=sr)

    def log_figure(self, tag, figure, step):
        self.writer.add_figure(tag, figure, step)

    def close(self):
        self.writer.close()
