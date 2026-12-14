# 🧠 Kripto Aladdin

Akıllı paranın izini süren, risk bütçesiyle düşünen kripto motoru. Binance spot USDT; kaldıraçsız, yalnız alım.
Önceki sistemlerin (KHS, KTS, KYT, KDL) hiçbir kuralını kullanmaz.

## A · Akıllı para ne yapıyor? (−6…+6 → BİRİKİM / NÖTR / DAĞITIM)
| İşaret | Veri | Okuma |
|---|---|---|
| Büyük trader ↔ kalabalık | Binance vadeli: en büyük %20 traderın dolar ağırlıklı L/S oranı vs tüm hesaplar | Büyükler long, kalabalık short → + |
| Açık pozisyon ↔ fiyat | 7g OI ve fiyat değişimi | Fiyat↑OI↑ yeni para + · fiyat↓OI↑ yeni short − |
| Kaldıraç kalabalığı | Vadeli prim endeksi (fonlamanın kaynağı) | Aşırı long − · aşırı short + |
| Coinbase primi | Coinbase BTC-USD vs Binance BTCUSDT | ABD kurumları alıyorsa + |
| Stablecoin basımı | DefiLlama toplam stablecoin arzı, 30g | Taze para girişi + |
| BlackRock ETF | IBIT para akışı göstergesi (CMF20) | Giriş + / çıkış − |

## B · Akıllı para hangi coinde?
Vadelisi olan en likit ~30 coin: büyük↔kalabalık ayrışması, OI↔fiyat, kaldıraç kalabalığı, spot agresif alıcı payındaki artış → coin skoru.

## C · Aladdin risk motoru
Aday coinler (BTC, ETH + skoru pozitif en fazla 6 coin) → risk paritesi (skor eğimi / oynaklık, BTC/ETH ≤ %40, diğerleri ≤ %15) →
hedef oynaklık %45 → akıllı para çarpanı (BİRİKİM 1, NÖTR 0,75, DAĞITIM 0,4) → korelasyon rejimi → kalan USDT.
Risk röntgeni (VaR/CVaR, risk katkısı, BTC betası), kriz provası ve **tahmini tasfiye mıknatısları** (OI artışlarından 10x/25x/50x kaldıraçla türetilen, henüz tetiklenmemiş tasfiye yığınları).

## Kanıt
Her işaret, geçmişte BTC'nin sonraki 7 günüyle (örtüşmesiz) sınanır; coin skoru haftalık kesitsel IC ile. Öz test: rastgele veride sahte kenar üretmez, gömülü kenarı yakalar, ileriye bakmaz.

## Çalışma
Günlük 08:41 TR (panel verisi, durum değişirse mail) · Pazar 11:17 TR (haftalık rapor maili).
Portföy: `portfoy.json` → `islemler: [{"tarih","coin","adet","fiyat"}]`, `aylik_katki_usdt`.
Actions → Kripto Aladdin → Run workflow (`haftalik` / `gunluk` / `selftest`).

_Vadeli veriler yalnızca akıllı paranın izini okumak için kullanılır. Bilgi amaçlıdır, yatırım tavsiyesi değildir._
