############################################
# imports
############################################

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch import nn
from torchmetrics.functional import mean_squared_error

############################################
# 1D CNN class
############################################

class Crispr1DCNN(pl.LightningModule):
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_sequence_30nt, x_features, _ = batch
        return self.forward(x_sequence_30nt, x_features)
    def validation_step(self, batch, batch_idx):
        x_sequence_30nt, x_features, y = batch
        y = torch.unsqueeze(y, 1)
        y_pred = self(x_sequence_30nt, x_features)
        loss = mean_squared_error(y_pred, y)
        self.log('val_loss', loss, prog_bar=True)
        return loss
    def forward(self, x_sequence_30nt, x_features):
        x_sequence_30nt = x_sequence_30nt.permute(0, 2, 1)
        cnn_sequence_40nt = self.cnn2(x_sequence_30nt)
        concat_layer = torch.cat((x_features, cnn_sequence_40nt), 1)
        out = self.dropout(self.relu(self.bn1(self.ln1(concat_layer))))
        out = self.dropout(self.relu(self.bn2(self.ln2(out))))
        out = self.dropout(self.relu(self.bn3(self.ln3(out))))
        out = self.ln4(out)
        return out
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3)
    def training_step(self, batch, batch_idx):
        x_sequence_30nt, x_features, y = batch
        y = torch.unsqueeze(y, 1)
        y_pred = self.forward(x_sequence_30nt, x_features)
        
        loss = mean_squared_error(y_pred, y)
        self.log("train_loss", loss, prog_bar=True)
        
        return loss

    def __init__(self, num_features):
        super().__init__()
        
        n = 32
        latent = 32
        self.cnn1 = nn.Sequential(nn.Conv1d(4, 2 * n, kernel_size=5, stride=2), nn.ReLU() , nn.Conv1d(2 * n, 2 * n, kernel_size=3, stride=2), nn.ReLU(), nn.Conv1d(2 * n, latent, kernel_size=1), nn.ReLU(), nn.Flatten())
        self.cnn2 = nn.Sequential(nn.Conv1d(4, 2 * n, kernel_size=5, stride=2), nn.ReLU(),  nn.Conv1d(2 * n, 2 * n, kernel_size=3, stride=2), nn.ReLU(), nn.Conv1d(2 * n, latent, kernel_size=1), nn.ReLU(), nn.Flatten())

        self.ln1 = nn.Linear(num_features+latent*6, 128)
        self.ln2 = nn.Linear(128, 64)
        self.ln3 = nn.Linear(64, 32)
        
        self.ln4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)            
        self.bn1=nn.BatchNorm1d(128)
        self.bn2=nn.BatchNorm1d(64)
        self.bn3=nn.BatchNorm1d(32)

    def on_train_epoch_end(self, outputs=None):
        if outputs is None or len(outputs) == 0:
            return
        avg_loss = torch.stack([x['loss'] for x in outputs if isinstance(x, dict) and 'loss' in x]).mean()
        self.log('train_loss', avg_loss, prog_bar=True)

    def on_validation_epoch_end(self, outputs=None):
        if outputs is None or len(outputs) == 0:
            return
        avg_loss = torch.stack([x['val_loss'] for x in outputs if isinstance(x, dict) and 'val_loss' in x]).mean()
        self.log('val_loss', avg_loss, prog_bar=True)

############################################
# GRU class
############################################

class CrisprGRU(pl.LightningModule):
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_sequence_30nt, x_features, _ = batch
        return self.forward(x_sequence_30nt, x_features)
    def validation_step(self, batch, batch_idx):
        x_sequence_30nt, x_features, y = batch
        y = torch.unsqueeze(y, 1)
        y_pred = self(x_sequence_30nt, x_features)
        loss = mean_squared_error(y_pred, y)
        self.log('val_loss', loss, prog_bar=True)
        return loss
    def __init__(self, num_features):
        super().__init__()
        self.gru2 = nn.GRU(4, 50,2, bidirectional=True,dropout=0.5)
        self.ln1 = nn.Linear(100+num_features, 128)
        self.ln2 = nn.Linear(128, 64)
        self.ln3 = nn.Linear(64, 32)
        self.ln4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.bn1=nn.BatchNorm1d(128)
        self.bn2=nn.BatchNorm1d(64)
        self.bn3=nn.BatchNorm1d(32)

    def on_train_epoch_end(self, outputs=None):
        if outputs is None or len(outputs) == 0:
            return
        avg_loss = torch.stack([x['loss'] for x in outputs if isinstance(x, dict) and 'loss' in x]).mean()
        self.log('train_loss', avg_loss, prog_bar=True)
    
    def on_validation_epoch_end(self, outputs=None):
        if outputs is None or len(outputs) == 0:
            return
        avg_loss = torch.stack([x['val_loss'] for x in outputs if isinstance(x, dict) and 'val_loss' in x]).mean()
        self.log('val_loss', avg_loss, prog_bar=True)

############################################
# CRISPRON
############################################

class CrisprOn1DCNN(pl.LightningModule):
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_sequence_30nt, x_features, _ = batch
        return self.forward(x_sequence_30nt, x_features)
    def validation_step(self, batch, batch_idx):
        x_sequence_30nt, x_features, y = batch
        y = torch.unsqueeze(y, 1)
        y_pred = self(x_sequence_30nt, x_features)
        loss = mean_squared_error(y_pred, y)
        self.log('val_loss', loss, prog_bar=True)
        return loss
    def __init__(self, num_features = 2790):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(4, 100, 3),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.AvgPool1d(2),
            nn.Flatten(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(4, 70, 5),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.AvgPool1d(2),
            nn.Flatten(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(4, 40, 7),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.AvgPool1d(2),
            nn.Flatten(),
        )
        self.dense_layers1 = nn.Sequential(
            nn.Linear(2790, 80),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.dense_layers2 = nn.Sequential(
            nn.Linear(80+num_features, 80),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(80, 60),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(60, 1),
        )        
    
    def on_train_epoch_end(self, outputs=None):
        if outputs is None or len(outputs) == 0:
            return
        avg_loss = torch.stack([x['loss'] for x in outputs if isinstance(x, dict) and 'loss' in x]).mean()
        self.log('train_loss', avg_loss, prog_bar=True)
    
    def on_validation_epoch_end(self, outputs=None):
        if outputs is None or len(outputs) == 0:
            return
        avg_loss = torch.stack([x['val_loss'] for x in outputs if isinstance(x, dict) and 'val_loss' in x]).mean()
        self.log('val_loss', avg_loss, prog_bar=True)
