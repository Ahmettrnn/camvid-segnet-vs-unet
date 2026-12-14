# CS4011 Proje 14 – Urban Road Scene Segmentation (SegNet vs U-Net, CamVid)

## Dosyalar
| Dosya | Ne işe yarar |
|---|---|
| `CamVid_SegNet_vs_UNet.ipynb` | Colab defteri: veri indirme, ön işleme, iki model, eğitim, test, grafikler, hata analizi |
| `camvid_segmentation.py` | Defterin aynısı, düz Python hali (`# %%` hücreleri) |
| `models.py` | SegNet ve U-Net tanımları (demo bunu kullanır) |
| `demo.py` | Canlı demo (Gradio): görüntü yükle → iki modelin çıktısı yan yana |

## Yapılacaklar (sırayla)

### 1. Eğitim (Colab, ~2 saat toplam)
1. `CamVid_SegNet_vs_UNet.ipynb` dosyasını Google Colab'da aç.
2. **Runtime → Change runtime type → T4 GPU**.
3. Hücreleri sırayla çalıştır. İlk hücre Drive'ı bağlar ve CamVid'i indirir.
   - İki kişiyseniz: Kişi A sadece SegNet hücresini (`TRAIN_UNET = False`), Kişi B sadece U-Net hücresini
     (`TRAIN_SEGNET = False`) çalıştırsın; **aynı Drive klasörüne** (`MyDrive/camvid_project`) yazın.
     (Ayrı hesaplardaysanız klasörü paylaşın ya da `*_best.pt` ve `*_history.json` dosyalarını birbirinize atın.)
4. İkisi de bitince 7–9. bölümleri çalıştır. Tüm çıktılar `MyDrive/camvid_project/` içine kaydedilir.
5. Colab bağlantısı koparsa: eğitim her epoch `*_history.json` ve en iyi `*_best.pt` dosyasını kaydeder.

### 2. Çıkan sonuçlar (slaytlarda kullanılacak)
- `class_distribution.png`, `samples.png` – veri seti
- `curves.png` – train/val loss ve mIoU eğrileri
- `results_table.csv`, `per_class_iou.png` – mIoU, sınıf bazında IoU, pixel acc, parametre sayısı, hız
- `confusion_matrices.png` – iki modelin confusion matrix'i
- `best_worst_examples.png`, `error_map.png` – başarılı/başarısız örnekler, hata haritası
- `summary.json` – sınır (boundary) ve iç bölge doğruluğu

### 3. Demo (laptop)
```bash
pip install torch torchvision gradio pillow numpy
git clone --depth 1 --filter=blob:none --sparse https://github.com/alexgkendall/SegNet-Tutorial
git -C SegNet-Tutorial sparse-checkout set CamVid
mkdir checkpoints   # Drive'dan segnet_best.pt ve unet_best.pt'yi buraya koy
python demo.py --ckpt ./checkpoints --examples ./SegNet-Tutorial/CamVid/test
```
Tarayıcıda açılan sayfada iki sekme var: herhangi bir görüntü yükleme ve ground truth'u olan test görüntüleri
(görüntü bazında mIoU da gösterir). GPU gerekmez; CPU'da görüntü başına ~1 sn. İnternetsiz de çalışır.
**Demonun ekran kaydını al** (yedek video zorunlu).

## Ayarlar (iki model için aynı)
352×480 girdi · 11 sınıf · void (11) eğitimde ve değerlendirmede yok sayılır · Cross-entropy · Adam lr 1e-3,
weight decay 1e-4, cosine LR · batch 4 · 60 epoch · en iyi model val mIoU'ya göre · flip + parlaklık augmentasyonu · seed 42.

## İsteğe bağlı ek deneyler (zaman kalırsa)
- `use_class_weights=True`: nadir sınıflar (direk, tabela, yaya) için median-frequency ağırlıkları.
- `SegNet(pretrained=True)`: encoder'ı ImageNet VGG16-BN ağırlıklarıyla başlatma (transfer learning).
Her deneyde çıktıların üzerine yazılmaması için `OUT_DIR`'i değiştir.
