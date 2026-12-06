# FiberWatch

**FiberWatch**, GPON erişim ağlarının fiziksel katman performansıyla ilişkili beş sayısal ölçüm girdisinden (`extra_loss_dB`, `osnr_dB`, `q_dB`, `log10_pre_fec_ber`, `rx_power_dBm`) hareketle veri kümesindeki hedef sınıfları tahmin eden, sınıf olasılıklarını gösteren ve teşhis kayıtlarını SQLite üzerinde saklayan Python/Streamlit tabanlı bir karar destek prototipidir.

Çalışma kapsamında lojistik regresyon, karar ağacı, KNN ve Random Forest modelleri karşılaştırılmış; ayarlanmış Random Forest modeli ile çapraz doğrulama ve özellik çıkarma (ablation) deneyleri gerçekleştirilmiştir. Prototip, doğrudan OLT/ONT veya ağ protokolü izleme yerine manuel ölçüm girişi, olasılık sunumu ve geçmiş kayıtların incelenmesine odaklanır; saha doğrulaması ve uzman geri bildirimli güncellemeler gelecek geliştirme adımları arasında yer alır.

## Windows Kurulum ve Çalıştırma

```powershell
cd <proje-klasoru>
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Windows'ta `run_fiberwatch.bat` dosyasına çift tıklayarak uygulamayı başlatabilir ve tarayıcıda açabilirsiniz.

## İlk Çalıştırma ve Demo Veriler

SQLite veritabanı ilk çalıştırmada otomatik olarak oluşturulur. `database/seed_demo.py` modülü uygulama başlatılırken veritabanını kontrol eder ve dört demo tanı kaydı ile Yes, No ve Uncertain örnek geri bildirimlerini idempotent olarak ekler.

Demo veriler `[Demo]` teknisyen adı ve `DEMO-CUST-*` / `DEMO-ONT-*` kimlikleriyle işaretlenmiştir. Uygulama yeniden başlatıldığında aynı `demo_key` değerleri tekrar eklenmez.

İlk seeding'i ayrıca manuel çalıştırmak için:

```powershell
python -m database.seed_demo
```

## Model ve Değerlendirme

Teslim modelinin metrikleri `models/metrics.json` dosyasındadır.

Sabit yapılandırmayı yeniden oluşturmak için:

```powershell
python -m ml.rebuild
```

Human-in-the-Loop kontrollü yeniden eğitim adayı:

```powershell
python -m ml.human_loop
```

Kontrollü yeniden eğitim üretim modelini otomatik değiştirmez. Yeni model mevcut bağımsız test üzerinde yeterli performans göstermeden uygulanmaz.

## Önemli Notlar

- Bu proje sentetik prototip verisine dayanmaktadır.
- Fault Class 0–4 fiziksel arıza adlarıyla eşlenmemiştir.
- Gerçek saha doğrulaması yapılmamıştır.
- SQLite veritabanı (`database/fiberwatch.db`) GitHub'a dahil edilmez; demo veriler ilk çalıştırmada otomatik oluşturulur.
