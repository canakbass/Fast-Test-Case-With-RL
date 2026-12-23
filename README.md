# RL ile Otomatik Test Case Üretimi

Python fonksiyonları için otomatik test girdisi üreten bir ders projesi. PPO ile eğitilmiş bir model, kodun koşullarından çıkarılan sınır değerleriyle birlikte, hedef fonksiyonda daha çok satır çalıştıran girdiler arar. Bulunan girdiler pytest koduna çevrilir.

## Ne yapar?

- **Sınır değer analizi:** Koddaki karşılaştırmaları AST ile bulur, denenecek değerleri çıkarır (`boundary_analysis.py`).
- **RL ile girdi arama:** Stable-Baselines3 PPO modeli girdi önerir. Yeni satır çalıştıran girdi ödül, tekrar ceza alır (`rl_module_v2.py`).
- **Hata bulma:** Fonksiyonun fırlattığı istisnaları, onlara yol açan girdiyle birlikte kaydeder.
- **pytest kodu:** `OPENAI_API_KEY` tanımlıysa kodu `gpt-4o-mini` yazar, değilse yerleşik şablon üretir (`llm_module.py`).
- **Kod metrikleri:** Radon ölçümleri ve fonksiyon çağrı grafiği (`analiz_module.py`).
- **Web arayüzü:** Hepsi Streamlit üzerinden kullanılabilir (`main.py`).

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Kullanım

Eğitilmiş model (`ppo_testgen_base.zip`) depoda hazırdır, ayrıca eğitim gerekmez. Komutları depo kök dizininde çalıştırın.

**Web arayüzü**

```bash
streamlit run main.py
```

**Koddan kullanım**

```python
from rl_module_v2 import generate_test_cases

code = '''
def calculate(a: int, b: int):
    if a < 0:
        return -1
    return a + b
'''

cases, info = generate_test_cases(code, model_path="ppo_testgen_base.zip", num_episodes=2)
print(len(cases), info["coverage_pct"])
```

**Testler**

```bash
python -m pytest tests
```

Selenium ile yazılmış üç arayüz testi, çalışan bir Streamlit sunucusu istediği için varsayılan olarak atlanır.

**Modeli yeniden eğitme (isteğe bağlı)**

```bash
python train_v2.py
```

10 örnek fonksiyonun her biri için 30.000 adım eğitir. `ppo_testgen_base.zip` varsa sıfırdan başlamaz, o modelin üzerine eğitir ve dosyayı günceller.

> **Uyarı:** Program, verilen kodu gerçekten çalıştırır; yalıtım yoktur. Güvenmediğiniz kodu yüklemeyin.

## Klasör yapısı

```
rl_module_v2.py         RL ortamı, eğitim ve test girdisi üretimi
boundary_analysis.py    Sınır değer analizi
llm_module.py           pytest kodu üretimi
analiz_module.py        Radon metrikleri ve çağrı grafiği
main.py                 Streamlit arayüzü
train_v2.py             Temel modelin eğitimi
code_analysis.py        Projenin kendi kod kalitesi grafikleri (*.png dosyalarını üretir)
ppo_testgen_*.zip       Eğitilmiş modeller (temel ve ince ayarlı)
train_codes/            Kısa örnek fonksiyonlar (eğitim listesi train_v2.py içindedir)
test_codes/             Arayüzde denemek için örnek dosyalar
tests/                  pytest testleri
MODEL_DOCUMENTATION.md  Gözlem, eylem ve ödül ayrıntıları
```

## Örnek sonuç

Depodaki temel modelle, 2 episode ve ince ayar olmadan `train_codes/` içindeki 10 numaralı örnekte satır kapsamı:

| Örnek | Kapsam |
|-------|--------|
| add, max_of_three, factorial, gcd, fibonacci, check_number, in_range | %100 |
| calculator | %91 |
| is_prime | %67 |
| grade | %64 |

Girdiler rastgele örneklendiği için sonuç çalıştırmadan çalıştırmaya değişebilir. Bu örnekler eğitimde kullanılanlara çok benzer; farklı kodda daha düşük sonuç beklenmelidir.

## Sınırlar

- Fonksiyon başına en çok 5 parametre; değerler -100 ile 100 arasındadır.
- `str`, `list`, `dict` ve `Tuple` olarak işaretlenmiş parametresi olan fonksiyonlar atlanır.
- Tipi yazılmamış parametrelere `float` verilir. Tam sayı bekleyen kodda bu, gerçekte hata olmayan `TypeError` sonuçları doğurabilir.
- Coverage satır bazlıdır ve programın kendi sayımıdır; `coverage.py` raporu değildir, dal kapsamı ölçülmez.
- Üretilen testler fonksiyonun o anki çıktısını doğru kabul eder. Var olan bir hatayı göstermez, sonraki değişiklikleri yakalar.
- Şablonla üretilen kod, test edilen dosyanın adını `target_code.py` varsayar. Dosyada sınıf varsa sınıf dışındaki fonksiyonlara test yazmaz.
