import torch
from torch import nn
from torch.nn import functional as F
import pytorch_lightning as pl
from torch.optim import lr_scheduler, AdamW
from torchmetrics import AUROC, Precision, Recall, Accuracy
import gc


class MLP(nn.Module):
    def __init__(self, n_elements=8):
        super().__init__()
        self.n_elements = n_elements
        self.mlp = torch.nn.Sequential(
            nn.Linear(75, 256),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.1),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.25),
            nn.Linear(128, 72),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.1),
            nn.Linear(72, n_elements)
        )
        
    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.mlp(x)
        return x.view(-1, self.n_elements)
    
    
class SingleEncoder(nn.Module):
    def __init__(self, n_elements=8):
        super().__init__()
        self.n_elements = n_elements
        self.conv = nn.Sequential(
            nn.Conv1d(1, 6, 5, padding=2),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(6),
            nn.Conv1d(6, 11, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(11),
            nn.Conv1d(11, 16, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(16)
        )

        
        self.mlp = torch.nn.Sequential(
            nn.Linear(6*16 + 25, 256),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.1),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.25),
            nn.Linear(128, 72),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.1),
            nn.Linear(72, n_elements)
        )

    def forward(self, x):
        x = x.view(x.shape[0], 3, 25)
        ints = x[:,0,:].view(x.shape[0], 1, 25)
        dm = x[:,1,:].view(x.shape[0], 1, 25)
        m = x[:,2,:].view(x.shape[0], 1, 25)
        m = m.view(m.shape[0], 25)
        x = torch.cat([ints, dm], 2)[:,:,:49]
        x = self.conv(x)
        x = torch.flatten(x, 1) 
        x = torch.cat([x, m], 1)
        x = self.mlp(x)
        return x.view(-1, self.n_elements)

    
    
class TwoChannels(nn.Module):
    def __init__(self, n_elements=8):
        super().__init__()
        self.n_elements = n_elements
        self.conv = nn.Sequential(
            nn.Conv1d(2, 6, 5, padding=2),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(6),
            nn.Conv1d(6, 11, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(11),
            nn.Conv1d(11, 16, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(16)
        )

        
        self.mlp = torch.nn.Sequential(
            nn.Linear(3*16+25, 256),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.1),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.25),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Dropout1d(p=0.1),
            nn.Linear(64, n_elements)
        )

    def forward(self, x):
        x = x.view(x.shape[0], 3, 25)
        int_dm = x[:,:2,:]
        m = x[:,2,:].view(x.shape[0], 1, 25)
        m = m.view(m.shape[0], 25)
        x = self.conv(int_dm)
        x = torch.flatten(x, 1) 
        x = torch.cat([x, m], 1)
        x = self.mlp(x)
        return x.view(-1, self.n_elements)
    
    
    
class TwoEncoders(nn.Module):
    def __init__(self, p=(0.1, 0.25, 0.1), n_elements=8):
        super().__init__()
        self.p = p
        self.n_elements = n_elements
        
        self.conv_ints = nn.Sequential(
            nn.Conv1d(1, 6, 5, padding=2),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(6),
            nn.Conv1d(6, 12, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(12),
            nn.Conv1d(12, 16, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(16)
        )
        
        self.conv_dm = nn.Sequential(
            nn.Conv1d(1, 6, 5, padding=2),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(6),
            nn.Conv1d(6, 12, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(12),
            nn.Conv1d(12, 16, 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(16)
        )

        self.mlp = torch.nn.Sequential(
            nn.Linear(6*16+25, 256),
            nn.LeakyReLU(),
            nn.Dropout1d(p=self.p[0]),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout1d(p=self.p[1]),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Dropout1d(p=self.p[2]),
            nn.Linear(64, n_elements)
        )

        
    def forward(self, x):
        x = x.view(x.shape[0], 3, 25)
        ints = x[:,0,:].view(x.shape[0], 1, 25)
        dm = x[:,1,:].view(x.shape[0], 1, 25)
        m = x[:,2,:].view(x.shape[0], 1, 25)
        m = m.view(m.shape[0], 25)
        ints = torch.flatten(self.conv_ints(ints), 1)
        dm = torch.flatten(self.conv_dm(dm), 1)
        x = torch.cat([ints, dm, m], 1)
        x = self.mlp(x)
        return x.view(-1, self.n_elements)
    
    def latent(self, x, layer):
        x = x.view(x.shape[0], 3, 25)
        ints = x[:,0,:].view(x.shape[0], 1, 25)
        dm = x[:,1,:].view(x.shape[0], 1, 25)
        m = x[:,2,:].view(x.shape[0], 1, 25)
        m = m.view(m.shape[0], 25)
        ints = torch.flatten(self.conv_ints(ints), 1)
        dm = torch.flatten(self.conv_dm(dm), 1)
        x = torch.cat([ints, dm, m], 1)
        x = self.mlp[:layer](x)
        return x
    

class LTTwoEncoders(pl.LightningModule):
    def __init__(self, channels=None, p=(0.1, 0.25, 0.1), 
                 lr=1e-5, loss=nn.BCEWithLogitsLoss(), 
                 a=2, b=5, threshold=0.5,
                 elements_list = ["Pd", "Ni", "Cu", "Ir", "Ag", "Ru", "Cl", "Br"]):
        super().__init__()
        self.threshold = threshold
        self.p = p
        self.lr = lr
        self.loss = loss
        self.alpha = a
        self.beta = b
        self.n_elements = len(elements_list)
        self.elements_list = elements_list

        if not channels:
            channels = [1, 6, 12, 16]
        self.channels = channels
        self.save_hyperparameters()

        
        
        self.conv_ints = nn.Sequential(
            nn.Conv1d(channels[0], channels[1], 5, padding=2),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(channels[1]),
            nn.Conv1d(channels[1], channels[2], 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(channels[2]),
            nn.Conv1d(channels[2], channels[3], 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(channels[3])
        )
        
        self.conv_dm = nn.Sequential(
            nn.Conv1d(channels[0], channels[1], 5, padding=2),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(channels[1]),
            nn.Conv1d(channels[1], channels[2], 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(channels[2]),
            nn.Conv1d(channels[2], channels[3], 3, padding=1),
            nn.MaxPool1d(2, 2),
            nn.BatchNorm1d(channels[3])
        )
        
        conv_out = 6 * channels[3] + 25

        self.mlp = torch.nn.Sequential(
            nn.Linear(conv_out, 256),
            nn.LeakyReLU(),
            nn.Dropout1d(p=self.p[0]),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout1d(p=self.p[1]),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Dropout1d(p=self.p[2]),
            nn.Linear(64, self.n_elements)
        )

    def load_metrics(self):
        self.ml_auroc = AUROC(task='multilabel', num_classes=self.n_elements, average="micro", thresholds=None)
        self.ml_precision = Precision(task='multilabel', num_classes=self.n_elements, average="micro", threshold=self.threshold)
        self.ml_recall = Recall(task='multilabel', num_classes=self.n_elements, average="micro", threshold=self.threshold)
        self.bin_auroc = AUROC(task='binary')
        self.train_bin_recall = Recall(task='binary', threshold=self.threshold)
        self.val_bin_recall = Recall(task='binary', threshold=self.threshold)
        
    def forward(self, x):
        x = x.view(x.shape[0], 3, 25)
        ints = x[:,0,:].view(x.shape[0], 1, 25)
        dm = x[:,1,:].view(x.shape[0], 1, 25)
        m = x[:,2,:].view(x.shape[0], 1, 25)
        m = m.view(m.shape[0], 25)
        ints = torch.flatten(self.conv_ints(ints), 1)
        dm = torch.flatten(self.conv_dm(dm), 1)
        x = torch.cat([ints, dm, m], 1)
        x = self.mlp(x)
        return x.view(-1, self.n_elements)
    
    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr = self.lr)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)
        return  {"optimizer": optimizer, "lr_scheduler": scheduler}

    
    def training_step(self, train_batch, batch_idx):
        x, y = train_batch
        logits = self.forward(x)
        loss = self.loss(logits,y)
        self.log("train_loss", loss)
        y1 = y.clone().to(torch.int32)
        self.log("train_auroc", self.ml_auroc(logits, y1))      
        self.log("train_precision", self.ml_precision(logits, y1))
        self.log("train_recall", self.ml_recall(logits, y1))
        return loss
    
    def validation_step(self, val_batch, batch_idx):
        x, y = val_batch
        y1 = y.clone().to(torch.int32)
        logits = self.forward(x)
        loss = self.loss(logits,y)
        self.log("val_loss", loss)
        self.aucs(logits, y1, 'val')
        
        self.log("val_precision", self.ml_precision(logits, y1))
        self.log("val_recall", self.ml_recall(logits, y1))

    def aucs(self, logits, labels, name):
        for i, elem in enumerate(self.elements_list):
            self.log(f"{name}_{elem}_auroc", self.bin_auroc(logits[:, i], labels[:, i]))
    
    def test_step(self, test_batch, batch_idx):
        x, y = test_batch
        y1 = y.clone().to(torch.int32)
        logits = self.forward(x)
        loss = self.loss(logits,y)
        self.log("test_loss", loss)
        self.aucs(logits, y1, 'test')
        gc.collect()
        
    def predict_step(self, batch, batch_idx: int , dataloader_idx: int = None):
        return self(batch)