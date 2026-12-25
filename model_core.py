"""Pure-NumPy CNN-LSTM implementation adapted from the submitted Colab notebook.
This module operates only on synthetic API-token sequences. It never opens or executes files.
"""
import numpy as np
API_VOCAB = [
    '<PAD>', 'CreateFileW', 'WriteFile', 'ReadFile', 'CloseHandle', 'GetProcAddress',
    'LoadLibraryW', 'VirtualAlloc', 'VirtualProtect', 'CreateThread', 'ResumeThread',
    'OpenProcess', 'WriteProcessMemory', 'SetWindowsHookExW', 'GetAsyncKeyState',
    'RegOpenKeyExW', 'RegSetValueExW', 'CryptEncrypt', 'CryptAcquireContextW',
    'FindFirstFileW', 'FindNextFileW', 'DeleteFileW', 'MoveFileExW', 'InternetOpenW',
    'InternetConnectW', 'HttpSendRequestW', 'WSAStartup', 'connect', 'send',
    'GetSystemDirectoryW', 'GetTempPathW', 'ShellExecuteW', 'CreateProcessW',
    'HeapAlloc', 'HeapFree', 'GetClientRect', 'BeginPaint', 'EndPaint',
    'DrawTextW', 'MessageBoxW', 'GetModuleHandleW'
]
TOKEN_TO_ID = {tok: idx for idx, tok in enumerate(API_VOCAB)}
ID_TO_TOKEN = {idx: tok for idx, tok in enumerate(API_VOCAB)}
VOCAB_SIZE = len(API_VOCAB)
SEQ_LEN = 24

def _sample_seq(pool, length=SEQ_LEN, noise_prob=0.12):
    seq = []
    for t in range(length):
        if np.random.rand() < noise_prob:
            seq.append(np.random.randint(1, VOCAB_SIZE))
        else:
            tok = pool[t % len(pool)]
            seq.append(TOKEN_TO_ID[tok])
    return np.array(seq, dtype=np.int32)

def generate_dataset(n_per_class=600):
    benign_pool = ['HeapAlloc', 'GetClientRect', 'BeginPaint', 'EndPaint', 'DrawTextW', 'HeapFree', 'FindFirstFileW', 'ReadFile', 'CloseHandle']
    ransom_pool = ['FindFirstFileW', 'FindNextFileW', 'CryptAcquireContextW', 'CryptEncrypt', 'WriteFile', 'MoveFileExW', 'DeleteFileW']
    spy_pool = ['SetWindowsHookExW', 'GetAsyncKeyState', 'CreateFileW', 'WriteFile', 'InternetOpenW', 'HttpSendRequestW']
    trojan_pool = ['VirtualAlloc', 'WriteProcessMemory', 'CreateThread', 'ResumeThread', 'RegSetValueExW', 'WSAStartup', 'connect']
    X, y, families = [], [], []
    for _ in range(n_per_class):
        X.append(_sample_seq(benign_pool))
        y.append(0)
        families.append('Benign')
    mal_per_fam = n_per_class // 3
    for fam, pool in [('Ransomware', ransom_pool), ('Spyware', spy_pool), ('Trojan', trojan_pool)]:
        for _ in range(mal_per_fam):
            X.append(_sample_seq(pool))
            y.append(1)
            families.append(fam)
    X = np.array(X, dtype=np.int32)
    y = np.array(y, dtype=np.int32)
    families = np.array(families)
    idx = np.random.permutation(len(y))
    return X[idx], y[idx], families[idx]


def compute_tfidf_weights(X_train, vocab_size=VOCAB_SIZE):
    df = np.zeros(vocab_size, dtype=np.float64)
    n_docs = len(X_train)
    for row in X_train:
        for tok in np.unique(row):
            df[tok] += 1.0
    idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
    return idf / np.max(idf)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

class HybridCNNLSTM:
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=16, conv_filters=16, kernel_size=3, lstm_units=16, lr=0.012):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.conv_filters = conv_filters
        self.kernel_size = kernel_size
        self.lstm_units = lstm_units
        self.lr = lr
        scale = 0.15
        self.embed_table = np.random.randn(vocab_size, embed_dim) * scale
        self.W_conv = np.random.randn(kernel_size, embed_dim, conv_filters) * scale
        self.b_conv = np.zeros(conv_filters, dtype=np.float64)
        in_dim = conv_filters + lstm_units
        out_dim = 4 * lstm_units
        self.W_lstm = np.random.randn(in_dim, out_dim) * scale
        self.b_lstm = np.zeros(out_dim, dtype=np.float64)
        self.W_cls = np.random.randn(lstm_units, 2) * scale
        self.b_cls = np.zeros(2, dtype=np.float64)
        self.idf = np.ones(vocab_size, dtype=np.float64)
        self.params = ['embed_table', 'W_conv', 'b_conv', 'W_lstm', 'b_lstm', 'W_cls', 'b_cls']
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t_step = 0

    def forward_cache(self, X_ids):
        batch_size, seq_len = X_ids.shape
        emb = self.embed_table[X_ids] * self.idf[X_ids][..., None]
        t_out = seq_len - self.kernel_size + 1
        conv_pre = np.zeros((batch_size, t_out, self.conv_filters), dtype=np.float64)
        for k in range(self.kernel_size):
            conv_pre += np.tensordot(emb[:, k:k + t_out, :], self.W_conv[k], axes=([2], [0]))
        conv_pre += self.b_conv
        conv_out = np.maximum(0.0, conv_pre)
        h = np.zeros((batch_size, self.lstm_units), dtype=np.float64)
        c = np.zeros((batch_size, self.lstm_units), dtype=np.float64)
        cache_lstm = []
        H = self.lstm_units
        for t in range(t_out):
            concat = np.concatenate([conv_out[:, t, :], h], axis=1)
            gates = concat @ self.W_lstm + self.b_lstm
            i = sigmoid(gates[:, :H])
            f = sigmoid(gates[:, H:2*H])
            g = np.tanh(gates[:, 2*H:3*H])
            o = sigmoid(gates[:, 3*H:])
            c_prev = c
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            cache_lstm.append((concat, i, f, g, o, c_prev, tanh_c))
        logits = h @ self.W_cls + self.b_cls
        probs = softmax(logits)
        cache = (X_ids, emb, conv_pre, conv_out, cache_lstm, h)
        return probs, cache

    def backward(self, probs, y_batch, cache):
        X_ids, emb, conv_pre, conv_out, cache_lstm, h = cache
        batch_size = len(y_batch)
        y_onehot = np.eye(2)[y_batch]
        dlogits = (probs - y_onehot) / batch_size
        grads = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        grads['W_cls'] = h.T @ dlogits
        grads['b_cls'] = np.sum(dlogits, axis=0)
        dh = dlogits @ self.W_cls.T
        dc = np.zeros_like(dh)
        t_out = conv_out.shape[1]
        H = self.lstm_units
        C = self.conv_filters
        dconv_out = np.zeros_like(conv_out)
        for t in reversed(range(t_out)):
            concat, i, f, g, o, c_prev, tanh_c = cache_lstm[t]
            do = dh * tanh_c
            dc = dc + dh * o * (1.0 - tanh_c * tanh_c)
            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc = dc * f
            dgates = np.concatenate([
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                dg * (1.0 - g * g),
                do * o * (1.0 - o),
            ], axis=1)
            grads['W_lstm'] += concat.T @ dgates
            grads['b_lstm'] += np.sum(dgates, axis=0)
            dconcat = dgates @ self.W_lstm.T
            dconv_out[:, t, :] = dconcat[:, :C]
            dh = dconcat[:, C:]
        dconv_pre = dconv_out * (conv_pre > 0.0)
        grads['b_conv'] = np.sum(dconv_pre, axis=(0, 1))
        demb = np.zeros_like(emb)
        for k in range(self.kernel_size):
            grads['W_conv'][k] = np.tensordot(emb[:, k:k + t_out, :], dconv_pre, axes=([0, 1], [0, 1]))
            demb[:, k:k + t_out, :] += np.tensordot(dconv_pre, self.W_conv[k], axes=([2], [1]))
        weighted_grad = demb * self.idf[X_ids][..., None]
        np.add.at(grads['embed_table'], X_ids, weighted_grad)
        for k in self.params:
            grads[k] = np.clip(grads[k], -5.0, 5.0)
        return grads

    def adam_step(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t_step += 1
        for k in self.params:
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * grads[k]
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (grads[k] ** 2)
            m_hat = self.m[k] / (1.0 - beta1 ** self.t_step)
            v_hat = self.v[k] / (1.0 - beta2 ** self.t_step)
            param = getattr(self, k)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict_proba(self, X_ids):
        probs, _ = self.forward_cache(X_ids)
        return probs


def build_and_train(seed=42, epochs=20, batch_size=64):
    """Reproduce the notebook experiment and return model, split data and metrics."""
    np.random.seed(seed)
    X, y, families = generate_dataset(n_per_class=600)
    X_train, y_train = X[:840], y[:840]
    X_val, y_val = X[840:960], y[840:960]
    X_test, y_test = X[960:], y[960:]
    model = HybridCNNLSTM(lr=0.012)
    model.idf = compute_tfidf_weights(X_train, VOCAB_SIZE)
    history=[]
    for ep in range(1, epochs+1):
        perm=np.random.permutation(len(X_train))
        Xb, yb=X_train[perm], y_train[perm]
        for start in range(0,len(Xb),batch_size):
            probs,cache=model.forward_cache(Xb[start:start+batch_size])
            grads=model.backward(probs,yb[start:start+batch_size],cache)
            model.adam_step(grads)
        train_probs=model.predict_proba(X_train)
        val_probs=model.predict_proba(X_val)
        train_loss=-np.mean(np.log(np.clip(train_probs[np.arange(len(y_train)),y_train],1e-12,1.0)))
        val_loss=-np.mean(np.log(np.clip(val_probs[np.arange(len(y_val)),y_val],1e-12,1.0)))
        train_acc=float(np.mean(np.argmax(train_probs,axis=1)==y_train)*100)
        val_acc=float(np.mean(np.argmax(val_probs,axis=1)==y_val)*100)
        history.append({"epoch":ep,"train_loss":float(train_loss),"validation_loss":float(val_loss),
                        "train_accuracy":train_acc,"validation_accuracy":val_acc})
    probs=model.predict_proba(X_test)
    pred=(probs[:,1]>=0.5).astype(np.int32)
    tp=int(np.sum((pred==1)&(y_test==1)))
    tn=int(np.sum((pred==0)&(y_test==0)))
    fp=int(np.sum((pred==1)&(y_test==0)))
    fn=int(np.sum((pred==0)&(y_test==1)))
    precision=tp/max(tp+fp,1)
    recall=tp/max(tp+fn,1)
    f1=2*precision*recall/max(precision+recall,1e-12)
    metrics={"n_test":int(len(y_test)),"tn":tn,"fp":fp,"fn":fn,"tp":tp,
             "accuracy":float((tp+tn)/len(y_test)),
             "precision":float(precision),"recall":float(recall),"f1":float(f1),
             "fpr":float(fp/max(fp+tn,1))}
    return model, (X_train,y_train,X_val,y_val,X_test,y_test,families[960:]), history, metrics
