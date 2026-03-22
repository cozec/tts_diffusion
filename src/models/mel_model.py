import torch
import torch.nn as nn

class DummyMelModel(nn.Module):
    """
    Dummy Mel Predictor to demonstrate the pipeline.
    In a real scenario, you would use a pretrained FastSpeech2, Tacotron2, or VITS encoder.
    """
    def __init__(self, vocab_size=256, embed_dim=256, n_mels=80):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # Sequence of convs mapping from embed_dim to n_mels
        self.convs = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(embed_dim, embed_dim, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(embed_dim, n_mels, 1)
        )

    def forward(self, text_seq):
        """
        text_seq: (B, T_text)
        Returns dummy mel_spec: (B, n_mels, T_text * 4)
        Note: We upsample length by 4 just as a naive representation of duration.
        """
        x = self.embedding(text_seq) # (B, T_text, embed_dim)
        x = x.transpose(1, 2) # (B, embed_dim, T_text)
        
        # Naive upsampling for duration
        x = nn.functional.interpolate(x, scale_factor=4, mode='nearest') # (B, embed_dim, T_text * 4)
        
        mel = self.convs(x) # (B, n_mels, T_text * 4)
        return mel
