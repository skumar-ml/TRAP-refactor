import torch
from pydantic import BaseModel, Field

class NegativePromptModel(BaseModel):
    negative_prompt: str = Field(...)

class SemanticLayoutGenerator(torch.nn.Module):
    """
    This network generates a semantic layout from a text and image embedding
    """
    def __init__(self, input_dim=1536, hidden_dim=512):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1024),
            torch.nn.ReLU()
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            torch.nn.Sigmoid()
        )

    def forward(self, text_embed, image_embed):
        combined = torch.cat([text_embed, image_embed], dim=1) # (1, 1536)
        encoded = self.encoder(combined) # (1, 1024)
        batch_size = encoded.shape[0]
        reshaped = encoded.view(batch_size, 256, 2, 2)
        layout = self.decoder(reshaped) # (1, 1, 64, 64)
        return layout


class SiameseSemanticNetwork(torch.nn.Module):
    """
    This network splits a CLIP image embedding into common and distinctive features
    """
    def __init__(self, image_embed_dim=512, text_embed_dim=1024, hidden_dim=1024, output_dim=1024):
        super().__init__()
        self.common_branch = torch.nn.Sequential(
            torch.nn.Linear(image_embed_dim, hidden_dim),
            torch.nn.BatchNorm1d(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
            torch.nn.BatchNorm1d(output_dim)
        )
        self.distinctive_branch = torch.nn.Sequential(
            torch.nn.Linear(image_embed_dim, hidden_dim),
            torch.nn.BatchNorm1d(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
            torch.nn.BatchNorm1d(output_dim)
        )
        self.text_projection = torch.nn.Linear(text_embed_dim, output_dim)
        self.semantic_bn = torch.nn.BatchNorm1d(output_dim, affine=True)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, image_embed, text_embed=None, mode='both'):
        common_features = self.common_branch(image_embed)
        distinctive_features = self.distinctive_branch(image_embed)
        if mode == 'common':
            return common_features
        elif mode == 'distinctive':
            return distinctive_features
        else:
            if text_embed is not None:
                projected_text = self.text_projection(text_embed)
                distinctive_features = self.semantic_bn(distinctive_features)
                semantic_weight = torch.sigmoid(projected_text)
                modulated_distinctive = distinctive_features * semantic_weight
                combined_features = common_features + modulated_distinctive
                return combined_features, common_features, modulated_distinctive
            return common_features + distinctive_features, common_features, distinctive_features