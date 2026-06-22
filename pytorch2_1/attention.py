import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

torch.manual_seed(42)

kor_vocab = {"<PAD>": 0, "사과를": 1, "먹었다": 2, "그는": 3, "마셨다": 4, "물을": 5}
inv_kor_vocab = {v: k for k, v in kor_vocab.items()}

eng_vocab = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "She": 3, "ate": 4, "an": 5, "apple": 6, "I": 7, "drank": 8, "juice": 9}
# 🛠️ 교정: kor_vocab.items()에서 eng_vocab.items()로 수정
inv_eng_vocab = {v: k for k, v in eng_vocab.items()}

class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        embedded = self.embedding(x)
        outputs, hidden = self.gru(embedded)
        return outputs, hidden
    
class BahdanauAttention(nn.Module):
    # 🛠️ 교정: hidded_dim -> hidden_dim 오타 수정
    def __init__(self, hidden_dim):
        super(BahdanauAttention, self).__init__()
        self.W_g = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, encoder_outputs, decoder_hidden):
        s_0 = decoder_hidden[-1]
        projected_s0 = self.W_g(s_0).unsqueeze(2)

        e = torch.bmm(encoder_outputs, projected_s0).squeeze(2)
        w = F.softmax(e, dim=1)

        # 🛠️ 교정: w,unsqueeze(1) 콤마 오타를 w.unsqueeze(1) 구조로 전면 교정 및 배치 텐서 연산 최적화
        c_t = torch.bmm(w.unsqueeze(1), encoder_outputs).squeeze(1)

        return c_t, w
    
class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim):
        super(Decoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.attention = BahdanauAttention(hidden_dim)
        self.gru = nn.GRU(emb_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    # 🛠️ 교정: last_hidded -> last_hidden 오타 수정
    def forward(self, current_input, last_hidden, encoder_outputs):
        embedded = self.embedding(current_input)
        c_t, w = self.attention(encoder_outputs, last_hidden)

        # 🛠️ 교정: 컨텍스트 벡터와 타겟 임베딩 결합 후 GRU 순전파 및 예측 스펙 완비
        rnn_input = torch.cat((embedded, c_t.unsqueeze(1)), dim=2)
        output, hidden = self.gru(rnn_input, last_hidden)
        
        predictions = self.fc(output.squeeze(1))
        return predictions, hidden, w

if __name__ == "__main__":
    EMB_DIM = 16
    HIDDEN_DIM = 16

    encoder = Encoder(len(kor_vocab), EMB_DIM, HIDDEN_DIM)
    decoder = Decoder(len(eng_vocab), EMB_DIM, HIDDEN_DIM)

    encoder_optimizer = optim.Adam(encoder.parameters(), lr=0.01)
    decoder_optimizer = optim.Adam(decoder.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    input_sentence = ["사과를", "먹었다"]
    input_indices = [kor_vocab[token] for token in input_sentence]
    input_tensor = torch.tensor([input_indices])

    target_sentence = ["I", "ate", "an", "apple", "<EOS>"]
    target_indices = [eng_vocab[token] for token in target_sentence]

    for epoch in range(120):
        encoder_optimizer.zero_grad()
        decoder_optimizer.zero_grad()

        enc_outputs, enc_hidden = encoder(input_tensor)

        dec_input = torch.tensor([[eng_vocab["<SOS>"]]])
        dec_hidden = enc_hidden

        loss = 0
        for t in range(len(target_indices)):
            predictions, dec_hidden, _ = decoder(dec_input, dec_hidden, enc_outputs)

            target_token = torch.tensor([target_indices[t]])
            loss += criterion(predictions, target_token)

            # Teacher Forcing 변환 적용
            dec_input = target_token.unsqueeze(0)

        loss.backward()
        encoder_optimizer.step()
        decoder_optimizer.step()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:3d} | 누적 손실: {loss.item():.4f}")

    print("\n번역 테스트>>")
    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        enc_outputs, enc_hidden = encoder(input_tensor)
        dec_input = torch.tensor([[eng_vocab["<SOS>"]]])
        dec_hidden = enc_hidden

        translated_words = []
        max_length = 6

        for t in range(max_length):
            predictions, dec_hidden, attention_weights = decoder(dec_input, dec_hidden, enc_outputs)
            top_idx = predictions.argmax(dim=1).item()
            word = inv_eng_vocab[top_idx]

            if word == "<EOS>":
                break

            translated_words.append(word)
            dec_input = torch.tensor([[top_idx]])

    print(f"입력 한글 문장: {' '.join(input_sentence)}")
    print(f"번역된 영어 문장: {' '.join(translated_words)}")