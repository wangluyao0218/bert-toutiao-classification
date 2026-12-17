import torch.nn as nn
from transformers import BertModel
class MultiClass(nn.Module):
    def __init__(self, model_path, num_classes, dropout):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_path)
        self.hidden_size = self.bert.config.hidden_size
        self.num_classes = num_classes
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.hidden_size, self.num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        out = out.last_hidden_state[:, 0, :]
        out = self.dropout(out)
        out_fc = self.fc(out)

        return out_fc