
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime

np.set_printoptions(precision=6, suppress=True)
class SimpleMLP_Flex:
    def __init__(self, input_size, hidden_size, output_size, lr=1.0, activation='sigmoid', seed=None, loss='mse'):
        if seed is not None:
            np.random.seed(seed)
        self.lr = float(lr)
        self.activation = activation
        self.loss = loss
        self.W1 = np.random.randn(hidden_size, input_size + 1) * 0.5
        self.W2 = np.random.randn(output_size, hidden_size + 1) * 0.5

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))
    @staticmethod
    def _sigmoid_deriv_from_y(y):
        return y * (1.0 - y)

    @staticmethod
    def _tanh(x):
        return np.tanh(x)
    @staticmethod
    def _tanh_deriv_from_y(y):
        return 1.0 - y**2

    @staticmethod
    def _relu(x):
        return np.maximum(0.0, x)
    @staticmethod
    def _relu_deriv_from_z(z):
        return (z > 0.0).astype(float)


    @staticmethod
    def _binary_cross_entropy(y_true, y_pred, eps=1e-12):
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    

    def _activate(self, z):
        if self.activation == 'sigmoid':
            return self._sigmoid(z)
        elif self.activation == 'tanh':
            return self._tanh(z)
        elif self.activation == 'relu':
            return self._relu(z)
        else:
            raise ValueError("Unknown activation: " + str(self.activation))

    def _activate_deriv(self, arg, cache_z=None):
        if self.activation == 'sigmoid':
            return self._sigmoid_deriv_from_y(arg)
        elif self.activation == 'tanh':
            return self._tanh_deriv_from_y(arg)
        elif self.activation == 'relu':
            return self._relu_deriv_from_z(cache_z)
        else:
            raise ValueError("Unknown activation: " + str(self.activation))
    def forward(self, X):
        n = X.shape[0]
        X_b = np.hstack([X, np.ones((n, 1))])
        z1 = X_b.dot(self.W1.T)
        a1 = self._activate(z1)
        a1_b = np.hstack([a1, np.ones((n, 1))])
        z2 = a1_b.dot(self.W2.T)
        a2 = self._sigmoid(z2)
        cache = {'X_b': X_b, 'z1': z1, 'a1': a1, 'a1_b': a1_b, 'z2': z2, 'a2': a2}
        return a2, cache

    def backward(self, y_true, cache):
        a2 = cache['a2']
        a1 = cache['a1']
        X_b = cache['X_b']
        a1_b = cache['a1_b']
        n = y_true.shape[0]

        if self.loss == 'mse':
            delta2 = (a2 - y_true) * self._sigmoid_deriv_from_y(a2)
            loss_val = float(np.mean((a2 - y_true)**2))
        elif self.loss == 'bce':
            delta2 = (a2 - y_true) 
            loss_val = self._binary_cross_entropy(y_true, a2)
        else:
            raise ValueError("Unknown loss: " + str(self.loss))

        gradW2 = (delta2.T.dot(a1_b)) / n

        if self.activation == 'relu':
            delta1 = (delta2.dot(self.W2[:, :-1])) * self._activate_deriv(None, cache['z1'])
        else:
            delta1 = (delta2.dot(self.W2[:, :-1])) * self._activate_deriv(a1)

        gradW1 = (delta1.T.dot(X_b)) / n

        self.W2 -= self.lr * gradW2
        self.W1 -= self.lr * gradW1

        return loss_val


    def fit(self, X, y, epochs=5000, verbose=False):
        history = []
        for ep in range(int(epochs)):
            a2, cache = self.forward(X)
            loss_val = self.backward(y, cache)
            history.append(loss_val)
            if verbose and (ep < 10 or ep % max(1, (epochs//10)) == 0):
                print(f"Ep {ep:5d} loss={loss_val:.8f}")
        return history

    def predict_proba(self, X):
        a2, _ = self.forward(X)
        return a2

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y = np.array([[0],[1],[1],[0]], dtype=float)


def evaluate_setting(hidden_size=2, lr=1.0, epochs=5000,
                     activation='sigmoid', seed=42, loss='mse', verbose=False):
    model = SimpleMLP_Flex(input_size=2, hidden_size=hidden_size, output_size=1,
                           lr=lr, activation=activation, loss=loss, seed=seed)
    history = model.fit(X, y, epochs=epochs, verbose=verbose)
    preds = model.predict(X).flatten()
    acc = float(np.mean(preds == y.flatten()))
    final_loss = float(history[-1])
    return {'hidden': hidden_size, 'lr': lr, 'epochs': epochs,
            'activation': activation, 'loss': loss,
            'acc': acc, 'final_loss': final_loss,
            'history': history, 'model': model}

def numerical_gradient_check(tol=1e-6,loss_type='mse'):
    np.random.seed(0)
    M = SimpleMLP_Flex(2, 2, 1, lr=0.1, activation='sigmoid', seed=0)
    eps = 1e-5
    a2, cache = M.forward(X)


    if loss_type == 'mse':
        delta2 = (a2 - y) * M._sigmoid_deriv_from_y(a2)
    elif loss_type == 'bce':
        delta2 = (a2 - y)
    else:
        raise ValueError("Unknown loss_type")
    gradW2_analytical = (delta2.T.dot(cache['a1_b'])) / X.shape[0]
    delta1 = (delta2.dot(M.W2[:, :-1])) * M._sigmoid_deriv_from_y(cache['a1'])
    gradW1_analytical = (delta1.T.dot(cache['X_b'])) / X.shape[0]

    gradW1_num = np.zeros_like(M.W1)
    gradW2_num = np.zeros_like(M.W2)

    def loss_for_weights(model):
        a2p, _ = model.forward(X)
        if loss_type == 'mse':
            return float(np.mean((a2p - y)**2))
        elif loss_type == 'bce':
            return -np.mean(y*np.log(a2p+1e-12) + (1-y)*np.log(1-a2p+1e-12))

    for i in range(M.W1.shape[0]):
        for j in range(M.W1.shape[1]):
            M.W1[i,j] += eps
            loss_p = loss_for_weights(M)
            M.W1[i,j] -= 2*eps
            loss_m = loss_for_weights(M)
            M.W1[i,j] += eps
            gradW1_num[i,j] = (loss_p - loss_m) / (2*eps)

    for i in range(M.W2.shape[0]):
        for j in range(M.W2.shape[1]):
            M.W2[i,j] += eps
            loss_p = loss_for_weights(M)
            M.W2[i,j] -= 2*eps
            loss_m = loss_for_weights(M)
            M.W2[i,j] += eps
            gradW2_num[i,j] = (loss_p - loss_m) / (2*eps)

    diff_W1 = np.linalg.norm(gradW1_analytical - gradW1_num) / (np.linalg.norm(gradW1_analytical) + np.linalg.norm(gradW1_num) + 1e-12)
    diff_W2 = np.linalg.norm(gradW2_analytical - gradW2_num) / (np.linalg.norm(gradW2_analytical) + np.linalg.norm(gradW2_num) + 1e-12)

    ok = (diff_W1 < tol) and (diff_W2 < tol)
    return {'diff_W1': diff_W1, 'diff_W2': diff_W2, 'ok': ok}

def run_experiments(save_dir="results", verbose=False):
    os.makedirs(save_dir, exist_ok=True)
    results = []

    for h in [1, 2, 4, 8]:
        r = evaluate_setting(hidden_size=h, lr=1.0, epochs=5000, activation='sigmoid', seed=42, verbose=False)
        results.append(r)

    for lr in [0.01, 0.1, 0.5, 1.0, 2.0]:
        r = evaluate_setting(hidden_size=2, lr=lr, epochs=5000, activation='sigmoid', seed=42, verbose=False)
        results.append(r)

    for ep in [500, 1000, 5000, 10000]:
        r = evaluate_setting(hidden_size=2, lr=1.0, epochs=ep, activation='sigmoid', seed=42, verbose=False)
        results.append(r)

    for act in ['sigmoid', 'tanh', 'relu']:
        r = evaluate_setting(hidden_size=4, lr=0.5, epochs=5000, activation=act, seed=42, verbose=False)
        results.append(r)

    

    rows = []
    for r in results:
        rows.append({
            'hidden': r['hidden'],
            'lr': r['lr'],
            'epochs': r['epochs'],
            'activation': r['activation'],
            'loss': r['loss'],
            'acc': r['acc'],
            'final_loss': r['final_loss']
        })
    df = pd.DataFrame(rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(save_dir, f"summary_experiments_{timestamp}.csv")
    xlsx_path = os.path.join(save_dir, f"summary_experiments_{timestamp}.xlsx")
    df.to_csv(csv_path, index=False)
    try:
        df.to_excel(xlsx_path, index=False)
    except Exception:
        pass

    plt.figure(figsize=(8,5))
    hist_default = evaluate_setting(hidden_size=2, lr=1.0, epochs=5000, activation='sigmoid', seed=42)['history']
    plt.plot(hist_default, label='hidden=2 lr=1.0 act=sigmoid')
    for act in ['sigmoid', 'tanh', 'relu']:
        hist = evaluate_setting(hidden_size=4, lr=0.5, epochs=5000, activation=act, seed=42)['history']
        plt.plot(hist, label=f"act={act} hidden=4 lr=0.5")
    plt.xlabel('Epoka')
    plt.ylabel('MSE (loss)')
    plt.title('Loss vs Epoki (wybrane ustawienia)')
    plt.legend()
    plt.grid(True)
    loss_png = os.path.join(save_dir, f"loss_plot_{timestamp}.png")
    plt.savefig(loss_png, dpi=150, bbox_inches='tight')
    plt.close()

    

    try:
        plt.figure(figsize=(6,4))
        df_hidden = df[df['activation']=='sigmoid'].groupby('hidden')['acc'].mean().reset_index()
        plt.plot(df_hidden['hidden'], df_hidden['acc'], marker='o')
        plt.xlabel('Hidden units')
        plt.ylabel('Accuracy')
        plt.title('Accuracy vs liczba neuronów (sigmoid)')
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, f"acc_vs_hidden_{timestamp}.png"), dpi=150, bbox_inches='tight')
        plt.close()
    except Exception:
        pass

    return {'df': df, 'csv': csv_path, 'xlsx': xlsx_path if os.path.exists(xlsx_path) else None, 'loss_png': loss_png}


def plot_bce_experiments(save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    plt.figure(figsize=(8,5))
    # bazowy model BCE (sigmoid, hidden=2)
    hist_default_bce = evaluate_setting(hidden_size=2, lr=1.0, epochs=5000,
                                        activation='sigmoid', seed=42, loss='bce')['history']
    plt.plot(hist_default_bce, label='hidden=2 lr=1.0 act=sigmoid BCE')

    # pozostałe aktywacje dla BCE
    for act in ['sigmoid', 'tanh', 'relu']:
        hist_bce = evaluate_setting(hidden_size=4, lr=0.5, epochs=5000,
                                    activation=act, seed=42, loss='bce')['history']
        plt.plot(hist_bce, label=f"act={act} hidden=4 lr=0.5 BCE")

    plt.xlabel('Epoka')
    plt.ylabel('BCE loss')
    plt.title('Loss vs Epoki (BCE)')
    plt.legend()
    plt.grid(True)

    loss_bce_png = os.path.join(save_dir, f"loss_bce_plot_{timestamp}.png")
    plt.savefig(loss_bce_png, dpi=150, bbox_inches='tight')
    plt.close()

    return loss_bce_png

def run_tests():
    reports = []

    m = SimpleMLP_Flex(2, 2, 1, lr=1.0, activation='sigmoid', loss='mse', seed=1)
    a2, cache = m.forward(X)
    reports.append(('forward_shape', a2.shape == (4,1)))
    reports.append(('forward_range', np.all((a2 >= 0.0) & (a2 <= 1.0))))

    grad_check = numerical_gradient_check(tol=1e-6)
    reports.append(('grad_check_diff_W1', grad_check['diff_W1']))
    reports.append(('grad_check_diff_W2', grad_check['diff_W2']))
    reports.append(('grad_check_pass', grad_check['ok']))

    grad_check_bce = numerical_gradient_check(tol=1e-6, loss_type='bce')
    reports.append(('grad_check_bce_diff_W1', grad_check_bce['diff_W1']))
    reports.append(('grad_check_bce_diff_W2', grad_check_bce['diff_W2']))
    reports.append(('grad_check_bce_pass', grad_check_bce['ok']))

    seed_accs = []
    seeds = list(range(10))
    for s in seeds:
        r = evaluate_setting(hidden_size=2, lr=1.0, epochs=5000,
                             activation='sigmoid', seed=s, loss='mse')
        seed_accs.append(r['acc'])
    seed_mean = float(np.mean(seed_accs))
    seed_std = float(np.std(seed_accs))
    reports.append(('stability_mean_acc_mse', seed_mean))
    reports.append(('stability_std_acc_mse', seed_std))

    baseline_mse = evaluate_setting(hidden_size=2, lr=1.0, epochs=5000,
                                    activation='sigmoid', seed=42, loss='mse')
    reports.append(('xor_baseline_acc_mse', baseline_mse['acc']))
    reports.append(('xor_baseline_final_loss_mse', baseline_mse['final_loss']))

    baseline_bce = evaluate_setting(hidden_size=2, lr=1.0, epochs=5000,
                                    activation='sigmoid', seed=42, loss='bce')
    reports.append(('xor_baseline_acc_bce', baseline_bce['acc']))
    reports.append(('xor_baseline_final_loss_bce', baseline_bce['final_loss']))

    assert bool(reports[0][1]), "Forward shape test failed"
    assert bool(reports[1][1]), "Forward range test failed"
    assert seed_mean >= 0.5, "Stabilność: średnia dokładność poniżej 0.5"
    assert (baseline_mse['acc'] >= 0.95) or (baseline_mse['final_loss'] < 0.02), "Baseline MSE nie nauczył XOR dobrze"
    assert (baseline_bce['acc'] >= 0.95) or (baseline_bce['final_loss'] < 0.02), "Baseline BCE nie nauczył XOR dobrze"

    return reports




def main():
    outdir = "results"
    os.makedirs(outdir, exist_ok=True)

    print("=== Uruchamiam eksperymenty dla XOR (MSE) ===")
    exp = run_experiments(save_dir=outdir, verbose=False)
    print(f"Wyniki zapisane: {exp['csv']}")
    if exp['xlsx']:
        print(f"Excel zapisany: {exp['xlsx']}")
    print(f"Wykres loss zapisany: {exp['loss_png']}")

    print("\n=== Wykres BCE vs Epoki ===")
    bce_plot = plot_bce_experiments(save_dir=outdir)
    print(f"Wykres BCE zapisany: {bce_plot}")

    print("\n=== Porównanie MSE vs BCE ===")

    mse_model = SimpleMLP_Flex(2, 2, 1, lr=1.0, activation='sigmoid', loss='mse', seed=42)
    hist_mse = mse_model.fit(X, y, epochs=2000, verbose=False)
    acc_mse = float(np.mean(mse_model.predict(X).flatten() == y.flatten()))
    print(f"MSE: final loss={hist_mse[-1]:.6f}, acc={acc_mse:.3f}")


    bce_model = SimpleMLP_Flex(2, 2, 1, lr=1.0, activation='sigmoid', loss='bce', seed=42)
    hist_bce = bce_model.fit(X, y, epochs=2000, verbose=False)
    acc_bce = float(np.mean(bce_model.predict(X).flatten() == y.flatten()))
    print(f"BCE: final loss={hist_bce[-1]:.6f}, acc={acc_bce:.3f}")


    plt.figure(figsize=(8,5))
    plt.plot(hist_mse, label=f"MSE (acc={acc_mse:.2f})")
    plt.plot(hist_bce, label=f"BCE (acc={acc_bce:.2f})")
    plt.xlabel("Epoka")
    plt.ylabel("Loss")
    plt.title("Porównanie MSE vs BCE dla XOR")
    plt.legend()
    plt.grid(True)
    cmp_png = os.path.join(outdir, "loss_cmp_mse_bce.png")
    plt.savefig(cmp_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Wykres porównawczy zapisany: {cmp_png}")

    print("\n=== Uruchamiam testy jednostkowe ===")
    tests = run_tests()
    print("Raport testów (krótko):")
    for t in tests:
        print("  ", t)

    print("\nPodsumowanie eksperymentów (pierwsze wiersze):")
    print(exp['df'].head().to_string(index=False))

    print("\nGotowe. Pliki w katalogu:", os.path.abspath(outdir))
if __name__ == "__main__":
    main()


#binarry cross entropy loss bo gradient na wyjsciu upraszcza się do a2-y co powinno poprawić zgodność z gradient check 