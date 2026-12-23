# 🤖 RL Test Case Generator - Model Dokümantasyonu

## 📋 Genel Bakış

Bu sistem, **Reinforcement Learning (Pekiştirmeli Öğrenme)** kullanarak Python kodları için otomatik test case'ler üreten bir sistemdir.

---

## 🧠 Model Bilgileri

| Özellik | Değer |
|---------|-------|
| **Algoritma** | PPO (Proximal Policy Optimization) |
| **Kütüphane** | Stable-Baselines3 |
| **Policy Network** | MlpPolicy (Multi-Layer Perceptron) |
| **Framework** | PyTorch |

### PPO Neden Seçildi?
- ✅ Continuous action space desteği (test değerleri sürekli değerler)
- ✅ Stabil eğitim (clipping ile büyük güncellemeleri önler)
- ✅ Sample efficient (az veriyle iyi öğrenir)
- ✅ On-policy algoritma (güvenli ve tahmin edilebilir)

---

## 📥 Observation Space (Model Girdisi)

Model, **35 boyutlu** bir observation vektörü alır:

```
Observation Vector [35 dim] = Code Features [20] + Coverage State [10] + Param Info [5]
```

### 1. Code Features (20 boyut)
Kodun statik analizi (AST'den çıkarılır):

| Index | Feature | Açıklama |
|-------|---------|----------|
| 0 | num_functions | Fonksiyon sayısı |
| 1 | num_classes | Sınıf sayısı |
| 2 | num_if | If statement sayısı |
| 3 | num_for | For loop sayısı |
| 4 | num_while | While loop sayısı |
| 5 | num_try | Try-except sayısı |
| 6 | num_return | Return statement sayısı |
| 7 | num_args | Kullanılmıyor (0) |
| 8 | max_depth | Kullanılmıyor (0) |
| 9 | num_comparisons | Karşılaştırma operatörü sayısı (>, <, ==) |
| 10 | num_bool_ops | Boolean operatör sayısı (and, or, not) |
| 11 | num_math_ops | Matematiksel operatör sayısı (+, -, *, /) |
| 12 | num_calls | Fonksiyon çağrısı sayısı |
| 13 | num_assignments | Atama sayısı |
| 14 | num_lines | Toplam satır sayısı |
| 15 | has_recursion | Özyineleme var mı (0/1) |
| 16 | num_params_first_func | İlk fonksiyonun parametre sayısı |
| 17 | num_branches | Dal sayısı (if/elif/else) |
| 18 | complexity_estimate | Tahmini karmaşıklık skoru |
| 19 | num_exceptions | Raise/exception sayısı |

### 2. Coverage State (10 boyut)
Mevcut test coverage durumu:

| Index | Feature | Açıklama |
|-------|---------|----------|
| 0 | coverage_pct | Bu episode'da kapsanan satır oranı |
| 1 | covered_lines | Kapsanan satır sayısı / 100 |
| 2 | last_reward | Son adımın ödülü / 10 |
| 3 | exceptions | Bulunan farklı exception sayısı / 5 |
| 4-9 | - | Kullanılmıyor (0) |

### 3. Parameter Info (5 boyut)

| Index | Feature | Açıklama |
|-------|---------|----------|
| 0 | num_params | Parametre sayısı / 5 |
| 1 | num_critical | Kritik değer sayısı / 20 |
| 2-4 | - | Kullanılmıyor (0) |

---

## 📤 Action Space (Model Çıktısı)

Model, **5 boyutlu continuous** bir action vektörü üretir:

```
Action Vector [5 dim] = [param1, param2, param3, param4, param5]
```

| Özellik | Değer |
|---------|-------|
| **Tip** | Continuous (Box) |
| **Range** | [-100, +100] |
| **Boyut** | 5 (maksimum 5 parametreye kadar destekler) |

### Tip Dönüşüm Kuralları

| Parametre Tipi | Dönüşüm |
|----------------|---------|
| `int` | `int(action_value)` |
| `float` ve tipi yazılmamış | `float(action_value)` |
| `str`, `list`, `dict`, `Tuple` | Desteklenmez; `get_all_functions` bu fonksiyonları atlar |

---

## 🎯 Reward Function (Ödül Fonksiyonu)

Her adımın ödülü şu bileşenlerin toplamıdır:

| Bileşen | Değer | Açıklama |
|---------|-------|----------|
| **Coverage** | `yeni satır sayısı * 10` | Bu episode'da ilk kez çalışan satırlar |
| **Efficiency** | `kapsanan satır / (test sayısı + 1) * 5` | Az testle çok coverage |
| **Exception** | `+15` | Bu episode'da ilk kez görülen exception türü |
| **Boundary** | değer başına `+2` veya `+0.5` | Kritik değere tam isabet veya bir uzağı |
| **Critical** | değer başına `+0.5` | Kritik değerler kümesine isabet |
| **Duplicate** | `-2` | Yeni satır çalıştırmayan test |

### Early Stopping Koşulları

| Koşul | Açıklama |
|-------|----------|
| Coverage ≥ 85% | Yeterli coverage'a ulaşıldı |
| Son 10 testte yeni satır yok | Model yeni şey üretemiyor |
| max_steps = 30 | Maksimum adım sayısına ulaşıldı |

---

## 🔄 Çalışma Senaryosu

1. Kod AST ile çözümlenir; 20 özellik, parametreler ve sınır değerler çıkarılır.
2. Parametresiz fonksiyon bir kez çalıştırılır.
3. Diğerlerinde önce sınır değerlerden en çok 5 girdi denenir.
4. Ardından model, episode başına en çok 30 girdi önerir; her girdi çalıştırılır ve çalışan satırlar `sys.settrace` ile kaydedilir.
5. Aynı fonksiyon ve girdi çiftleri ayıklanır, sonuç listesi ve coverage bilgisi döner.

---

## 🏗️ Sistem Mimarisi

```
┌──────────────────────────────────────────────────────────────────────┐
│                         FAST TEST CASE GENERATOR                      │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐            │
│  │   main.py   │────▶│ rl_module   │────▶│  coverage   │            │
│  │ (Streamlit) │     │   _v2.py    │     │ (settrace)  │            │
│  └─────────────┘     └─────────────┘     └─────────────┘            │
│         │                   │                   │                    │
│         │                   ▼                   │                    │
│         │           ┌─────────────┐             │                    │
│         │           │    PPO      │             │                    │
│         │           │   Model     │             │                    │
│         │           │ (SB3)       │             │                    │
│         │           └─────────────┘             │                    │
│         │                   │                   │                    │
│         ▼                   ▼                   ▼                    │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐            │
│  │  boundary   │     │   analiz    │     │    llm      │            │
│  │ _analysis   │     │  _module    │     │  _module    │            │
│  │    .py      │     │    .py      │     │    .py      │            │
│  └─────────────┘     └─────────────┘     └─────────────┘            │
│         │                   │                   │                    │
│         └───────────────────┴───────────────────┘                    │
│                             │                                        │
│                             ▼                                        │
│                    ┌─────────────────┐                               │
│                    │  pytest code    │                               │
│                    │   generation    │                               │
│                    └─────────────────┘                               │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Model Dosyaları

| Dosya | Açıklama |
|-------|----------|
| `ppo_testgen_base.zip` | Ana eğitilmiş model (10 fonksiyon, 30k step/fonksiyon) |
| `ppo_testgen_finetuned.zip` | Fine-tune edilmiş model (kullanıcı kodu üzerinde) |

### Model Yükleme

```python
from stable_baselines3 import PPO

# Model yükle
model = PPO.load("ppo_testgen_base.zip", env=env)

# Prediction yap
action, _ = model.predict(observation, deterministic=False)
```

---

## 🔧 Eğitim Parametreleri

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| `learning_rate` | 3e-4 | Öğrenme oranı |
| `n_steps` | 2048 | Her update için adım sayısı |
| `batch_size` | 64 | Mini-batch boyutu |
| `n_epochs` | 10 | Her update için epoch sayısı |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | GAE lambda |
| `clip_range` | 0.2 | PPO clip range |
| `ent_coef` | 0.01 | Entropi katsayısı |
| `total_timesteps` | 300,000 | Toplam eğitim adımı (10 fonksiyon × 30k) |

---

## ⚠️ Bilinen Limitasyonlar

1. **Maksimum 5 Parametre**: Action space 5 boyutlu
2. **Sadece Sayısal Tipler**: int ve float desteklenir
3. **Metin/Liste/Dict/Tuple Desteği Yok**: Bu parametreleri olan fonksiyonlar atlanır
4. **İç İçe Bloklar**: Derin nested if'lerde coverage düşebilir

---

## 🚀 Gelecek İyileştirmeler (Planlanan)

1. **Block-Level Targeting**: Her if bloğu için ayrı hedefleme
2. **Path Coverage**: Tüm execution path'leri kaplama
3. **Symbolic Execution**: Constraint-based test generation
4. **Daha Büyük Action Space**: 10+ parametre desteği
5. **Complex Types**: List, Dict, Custom class desteği

---

## 📚 Referanslar

- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [PPO Paper (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Radon Code Metrics](https://radon.readthedocs.io/)

---

*Son güncelleme: Aralık 2026*
