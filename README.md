# sbv2.cpp

Style-Bert-VITS2 (日本語 JP-Extra モデル) を **ggml** で推論し、**OpenJTalk** で日本語テキストを音素・アクセントへ変換する C++ 推論ライブラリと、モデルを GGUF 形式へ変換する Python コンバータです。

```
text
  │
  ▼
OpenJTalk frontend ──► 音素 / アクセント / word2ph
  │
  ▼
DeBERTa-v2 (GGUF, ggml) ──► BERT 特徴量
  │
  ▼
Style-Bert-VITS2 JP-Extra (GGUF, ggml)
  │  TextEncoder → SDP/DP → Flow → Decoder
  ▼
44.1 kHz mono WAV
```

## 対応範囲

- 日本語 Style-Bert-VITS2 **JP-Extra** モデル
- 音素化・アクセント推定: OpenJTalk (r9y9/open_jtalk) のフロントエンド
- BERT 特徴量: `ku-nlp/deberta-v2-large-japanese-char-wwm` (DeBERTa-v2, 22 層目まで)
- 推論: ggml CPU バックエンド
- モデル形式: GGUF v3 (F32 / F16 ウェイト)
- スタイルベクトル、複数スタイル、複数話者 ID に対応
- CPU のみ (GPU バックエンドは未実装)

通常の日本語モデル (JP-Extra でないモデル) はコンバータが変換できますが、動作確認は JP-Extra を対象にしています。

## ディレクトリ構成

```
CMakeLists.txt
python/convert_sbv2_to_gguf.py   # Style-Bert-VITS2 / DeBERTa → GGUF
src/
  sbv2.h / sbv2.cpp              # 高レベル API (TTS)
  vits.h / vits.cpp              # VITS 推論 (TextEncoder, SDP, DP, Flow, Decoder)
  bert.h / bert.cpp              # DeBERTa-v2 推論
  japanese_g2p.h / japanese_g2p.cpp
  openjtalk_frontend.h / .cpp    # OpenJTalk frontend
  normalizer.h / .cpp            # 日本語テキスト正規化
  tokenizer.h / .cpp             # 日本語 BERT 文字トークナイザ
  gguf_model.h / .cpp            # GGUF ローダ
  ggml_ops.h / .cpp              # ggml による線形・畳み込み演算
  ggml_graph_ops.h               # 複数演算をまとめたグラフ構築ヘルパー
  spline.h / .cpp                # SDP ConvFlow の逆スプライン
  wav.h / .cpp                   # WAV 出力
  main.cpp                       # sbv2-cli
scripts/download_openjtalk_dict.sh
benchmarks/benchmark.py          # Python パフォーマンステスト
examples/load_from_memory.cpp    # メモリ上の GGUF からロードする例
third_party/utf8proc/            # NFKC 正規化
tests/
```

## 実装方針

ggml / llama.cpp のサンプルに合わせ、モデルのロードとグラフ実行は次の構成にしています。

- 重みのロード
  - `gguf_init_from_file` を `no_alloc = true` で呼び、テンソルメタデータだけを作成
  - `ggml_backend_alloc_ctx_tensors_from_buft` で CPU バックエンドバッファを確保
  - GGUF ファイルからテンソルデータを読み込み、`ggml_backend_tensor_set` で転送
  - `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` を設定
  - これにより、重みは `ggml_backend_sched` から事前割り当て済みのリーフとして扱われます
- グラフ実行
  - モデルごとに `ggml_backend_sched` を 1 つ保持し、グラフ間で計算バッファを再利用
  - 1 演算ごとに scheduler をリセットして実行するのではなく、可能な単位でグラフをまとめて実行
  - BERT: Q/K/V/相対位置投影を 1 グラフ、attention 後の dense + LayerNorm + FFN を 1 グラフ
  - VITS encoder: Q/K/V、conv_o、FFN をそれぞれ 1 グラフ
  - VITS decoder: conv_pre から upsample / resblock / conv_post / tanh までを 1 グラフ
- 精度と速度のバランス
  - BERT / VITS encoder / flow の im2col は F32 (精度優先)
  - VITS decoder の im2col は F16 (速度優先。出力の差は最大約 1e-3、相関係数 0.99999 以上)
  - F16 ウェイトのモデルにも対応。bias / LayerNorm の gamma・beta はグラフ内で F32 に変換して加算
- 並列化
  - VITS の relative attention は、系列長が大きい場合に `(head, time)` のタスクを `std::thread` で並列実行
  - BERT の attention は系列長が短いためホスト側の逐次処理
- 計測
  - 環境変数 `SBV2_PROFILE=1` を設定すると、G2P / BERT / VITS と VITS 内部 (enc_p / sdp+dp / flow / decoder) の所要時間を stderr に出力

## ビルド

必要条件:

- CMake 3.20 以上
- C++17 コンパイラ
- Git (初回ビルド時に ggml と open_jtalk を取得する場合)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

デフォルトでは `FetchContent` が以下を固定コミットで取得します。

- ggml: `ggml-org/ggml`
- open_jtalk: `r9y9/open_jtalk`

オフライン環境やローカルにソースがある場合は、`FETCHCONTENT_SOURCE_DIR_*` で指定できます。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_GGML=/path/to/ggml \
  -DFETCHCONTENT_SOURCE_DIR_OPEN_JTALK=/path/to/open_jtalk
cmake --build build -j
```

ビルド成果物:

- `build/libsbv2.a`
- `build/sbv2-cli`
- `build/sbv2-example-memory` (`SBV2_BUILD_EXAMPLES=ON` のとき)

## OpenJTalk 辞書

OpenJTalk の辞書はソースリポジトリに含まれていないため、別途取得します。

```bash
bash scripts/download_openjtalk_dict.sh data
# data/open_jtalk_dic_utf_8-1.11 が展開されます
```

このリリースは `r9y9/open_jtalk` の v1.11.1 向け辞書です。

## GGUF への変換

Python 側の依存関係:

```bash
python -m pip install numpy safetensors
# または
python -m pip install -r python/requirements.txt
```

### 1. VITS モデル

Style-Bert-VITS2 のモデルディレクトリには通常、`config.json`、`*.safetensors`、`style_vectors.npy` が入っています。

```bash
python python/convert_sbv2_to_gguf.py \
  --model  model_assets/tsukuyomi-chan/tsukuyomi-chan_e200_s5200.safetensors \
  --config model_assets/tsukuyomi-chan/config.json \
  --style-vectors model_assets/tsukuyomi-chan/style_vectors.npy \
  --output tsukuyomi.gguf
```

`--dtype f16` を指定するとウェイトを F16 で保存できます (デフォルトは F32)。F16 はサイズが半分になりますが、音質がわずかに低下する場合があります。

### 2. BERT (DeBERTa-v2) モデル

`ku-nlp/deberta-v2-large-japanese-char-wwm` のローカルディレクトリを用意します。必要なファイルは `config.json`、`vocab.txt`、`model.safetensors` です。

```bash
python python/convert_sbv2_to_gguf.py \
  --bert-model /path/to/deberta-v2-large-japanese-char-wwm \
  --bert-output jp_bert.gguf
```

2 つの変換を 1 回のコマンドで実行することもできます。

```bash
python python/convert_sbv2_to_gguf.py \
  --model model.safetensors --config config.json --style-vectors style_vectors.npy \
  --output model.gguf \
  --bert-model /path/to/deberta-v2-large-japanese-char-wwm \
  --bert-output jp_bert.gguf
```

### コンバータが行うこと

- `weight_norm` (`weight_g` / `weight_v`) を推論用の `weight` に復元
- 学習専用の posterior encoder / discriminator / SDP posterior flow を除外
- PyTorch のレイアウトから ggml のレイアウトへ変換
  - Linear: `[out, in]` → `[in, out]`
  - Conv1d: `[out, in, k]` → `[k, in, out]`
  - ConvTranspose1d: `[in, out, k]` → `[k, out, in]`
  - Depthwise Conv1d: `[channels, 1, k]` → `[k, 1, channels]`
  - Embedding: `[n, hidden]` → `[hidden, n]`
  - 相対位置埋め込み: `[1, 2w+1, d]` → `[d, 2w+1]`
- GGUF のテンソルデータは ggml の規約に合わせ、ne0 が最速になる Fortran 順で書き込み
- VITS の設定・記号表・スタイル名・話者名・スタイルベクトルを GGUF メタデータ / テンソルに埋め込み
- BERT の設定・語彙・必要な層 (24 層モデルなら先頭 22 層) を GGUF に埋め込み

## CLI の使い方

```bash
./build/sbv2-cli \
  --vits model.gguf \
  --bert jp_bert.gguf \
  --dict data/open_jtalk_dic_utf_8-1.11 \
  --text "こんにちは、世界。" \
  --out out.wav
```

主なオプション:

```
--text TEXT          合成するテキスト
--text-file FILE     UTF-8 テキストファイルから読み込み
--out FILE           出力 WAV (mono 16-bit PCM)
--style NAME         スタイル名 (例: Neutral, Happy)
--style-id ID        スタイル ID
--style-weight F     スタイル補間の重み (デフォルト 1.0)
--speaker NAME|ID    話者名または ID (デフォルト 0)
--sdp-ratio F        SDP と DP の混合比 (デフォルト 0.2)
--noise F            サンプリングノイズ (デフォルト 0.6)
--noise-w F          長さ予測のノイズ (デフォルト 0.8)
--length F           長さスケール (デフォルト 1.0)
--seed N             乱数シード (0 はランダム)
--threads N          CPU スレッド数 (デフォルト 4)
--list-styles        スタイル一覧を表示
--list-speakers      話者一覧を表示
```

利用可能なスタイルはモデルから取得できます。

```bash
./build/sbv2-cli --vits model.gguf --bert jp_bert.gguf \
  --dict data/open_jtalk_dic_utf_8-1.11 --list-styles
```

## ライブラリとして使う

```cpp
#include "sbv2.h"
#include "wav.h"

int main() {
    sbv2::TTS tts;
    sbv2::EngineOptions options;
    options.vits_gguf = "model.gguf";
    options.bert_gguf = "jp_bert.gguf";
    options.openjtalk_dict = "data/open_jtalk_dic_utf_8-1.11";
    options.n_threads = 4;
    tts.load(options);

    sbv2::SynthesisParams params;
    params.sdp_ratio = 0.2f;
    params.noise = 0.6f;
    params.noise_scale_w = 0.8f;
    params.length = 1.0f;
    params.speaker_id = 0;

    const int style = tts.style_id("Neutral");
    auto audio = tts.synthesize("こんにちは、世界。", params, style, 1.0f);
    sbv2::write_wav_pcm16("out.wav", audio, tts.config().sample_rate);
}
```

公開 API は `src/sbv2.h` にあります。

```cpp
struct EngineOptions {
    std::string vits_gguf;
    std::string bert_gguf;
    ByteView vits_gguf_bytes;   // 非空ならパスより優先
    ByteView bert_gguf_bytes;   // 非空ならパスより優先
    std::string openjtalk_dict;
    int n_threads = 4;
};

class TTS {
public:
    void load(const EngineOptions& options);
    std::vector<float> synthesize(const std::string& text,
                                  const SynthesisParams& params = {},
                                  int style_id = 0,
                                  float style_weight = 1.0f);
    const VitsConfig& config() const;
    const BertConfig& bert_config() const;
    int style_id(const std::string& name) const;
    int speaker_id(const std::string& name) const;
};
```

`synthesize` は 44.1 kHz (モデルの `sample_rate`) のモノラル float 波形を返します。`write_wav_pcm16` は Style-Bert-VITS2 と同様に最大振幅で正規化して 16-bit PCM WAV を書き出します。

### メモリ上の GGUF からロード

ファイルパスの代わりに、GGUF のバイト列からロードできます。`ByteView` は非所有ビューなので、指すメモリは `TTS::load()` が戻るまで有効にしてください。`load()` は重みを内部のバックエンドバッファへコピーするため、ロード完了後に元のバイト列を解放できます。

```cpp
#include <fstream>
#include <iterator>
#include <vector>

#include "sbv2.h"
#include "wav.h"

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                                std::istreambuf_iterator<char>());
}

int main() {
    auto vits_bytes = read_file("model.gguf");
    auto bert_bytes = read_file("jp_bert.gguf");

    sbv2::EngineOptions options;
    options.vits_gguf_bytes = vits_bytes;  // std::vector<uint8_t> から暗黙変換
    options.bert_gguf_bytes = bert_bytes;
    options.openjtalk_dict = "data/open_jtalk_dic_utf_8-1.11";

    sbv2::TTS tts;
    tts.load(options);

    // load() 後は元のバイト列を解放してもよい
    vits_bytes.clear();
    bert_bytes.clear();

    auto audio = tts.synthesize("こんにちは、世界。");
    sbv2::write_wav_pcm16("out.wav", audio, tts.config().sample_rate);
}
```

ポインタとサイズを直接渡す場合は `ByteView(data, size)` を使います。

```cpp
options.vits_gguf_bytes = sbv2::ByteView(ptr, size);
```

ロード中は入力のバイト列と内部の重みバッファが同時に存在するため、その分の一時的なピークメモリが必要です。ロード完了後に元のバイト列を解放すれば、通常のファイルロードと同じメモリ量に戻ります。

実行可能な例は [examples/load_from_memory.cpp](examples/load_from_memory.cpp) にあります。

```bash
./build/sbv2-example-memory model.gguf jp_bert.gguf \
  data/open_jtalk_dic_utf_8-1.11 "こんにちは、世界。" out.wav
```

## GGUF 仕様

### VITS

- `general.architecture = "style-bert-vits2"`
- メタデータ:
  - `sbv2.version`, `sbv2.is_jp_extra`, `sbv2.sample_rate`, `sbv2.hop_length`
  - `sbv2.n_speakers`, `sbv2.num_styles`, `sbv2.gin_channels`
  - `sbv2.inter_channels`, `sbv2.hidden_channels`, `sbv2.filter_channels`
  - `sbv2.n_heads`, `sbv2.n_layers`, `sbv2.kernel_size`
  - `sbv2.resblock_kernel_sizes`, `sbv2.resblock_dilation_sizes`
  - `sbv2.upsample_rates`, `sbv2.upsample_kernel_sizes`, `sbv2.upsample_initial_channel`
  - `sbv2.n_flow_layer`, `sbv2.n_layers_trans_flow`, `sbv2.flow_kernel_size`
  - `sbv2.sdp_n_flows`, `sbv2.sdp_filter_channels`, `sbv2.sdp_kernel_size`
  - `sbv2.dp_filter_channels`, `sbv2.dp_kernel_size`
  - `sbv2.symbols`, `sbv2.style_names`, `sbv2.speaker_names`
  - `sbv2.tone_start`, `sbv2.language_id`, `sbv2.num_tones`, `sbv2.num_languages`, `sbv2.bert_dim`
- テンソル名は Style-Bert-VITS2 の state dict 名を使用 (例: `enc_p.encoder.attn_layers.0.conv_q.weight`, `dec.resblocks.0.convs1.0.weight`, `sdp.flows.3.proj.weight`)。
- `style_vectors` テンソルは `[256, num_styles]`。

### BERT

- `general.architecture = "deberta-v2"`
- メタデータ:
  - `bert.hidden_size`, `bert.num_attention_heads`, `bert.attention_head_size`
  - `bert.num_hidden_layers`, `bert.num_layers_used`
  - `bert.intermediate_size`, `bert.max_position_embeddings`, `bert.max_relative_positions`, `bert.position_buckets`, `bert.pos_ebd_size`
  - `bert.relative_attention`, `bert.share_att_key`, `bert.pos_att_type`
  - `bert.conv_kernel_size`, `bert.conv_act`, `bert.norm_rel_ebd`, `bert.hidden_act`
  - `bert.layer_norm_eps`
  - `bert.vocab`, `bert.vocab_size`, `bert.pad_token_id`, `bert.cls_token_id`, `bert.sep_token_id`, `bert.unk_token_id`, `bert.do_lower_case`
- テンソル名は Hugging Face の DeBERTa-v2 state dict から `deberta.` プレフィックスを除いた名前 (例: `embeddings.word_embeddings.weight`, `encoder.layer.0.attention.self.query_proj.weight`)。
- Style-Bert-VITS2 は `hidden_states[-3]` を使うため、24 層モデルでは先頭 22 層を保存します (`bert.num_layers_used`)。

## 検証

開発時には以下の比較を行いました。

- OpenJTalk frontend / G2P: 参照 Style-Bert-VITS2 の `g2p()` と音素・アクセント・`word2ph` が一致
- テキスト正規化: 数字・通貨・記号を含むテキストで参照 `normalize_text()` と一致
- DeBERTa-v2: 参照 PyTorch の `hidden_states[-3]` と最大絶対誤差 約 2.4e-5
- VITS: 固定入力で `m_p` / `logs_p` が最大絶対誤差 約 1e-6、音声長 (duration) が一致
- 音声: 参照 PyTorch の VITS 出力と相関係数 約 0.9999
- 演算テスト: `tests/test_ops.cpp` で Linear / Conv1d / ConvTranspose1d を確認
- グラフ化・並列化後も出力は従来と一致 (VITS 出力の差 0、BERT 出力の差 約 6.7e-6)
- decoder の F16 im2col 化による出力差: 最大約 1.1e-3、相関係数 約 0.999998

テスト用の実行ファイル:

```bash
./build/sbv2_test_ops
./build/sbv2_test_g2p <openjtalk_dict_dir> <vocab.txt> "こんにちは、世界。"
./build/sbv2_test_bert <bert.gguf> "こんにちは、世界。"
./build/sbv2_test_vits <vits.gguf> <input.bin> <out.f32>
```

`tests/test_vits.cpp` の入力形式はソースを参照してください。

## パフォーマンステスト

Python 標準ライブラリのみで動くベンチマークスクリプトを用意しています。

```bash
python3 benchmarks/benchmark.py \
  --vits model.gguf \
  --bert jp_bert.gguf \
  --dict data/open_jtalk_dic_utf_8-1.11 \
  --threads 1,2,4,8 \
  --texts short,medium,long \
  --runs 3 \
  --json benchmarks/results.json
```

- `short` (9 文字), `medium` (27 文字), `long` (69 文字) の 3 種類のテキストを実行
- 各条件でウォームアップ後に複数回実行し、中央値・平均・最小・最大を JSON に保存
- CLI の出力から model load / synthesis / audio 長を取得
- `SBV2_PROFILE=1` で G2P / BERT / VITS と、VITS 内部 (enc_p / sdp+dp / flow / decoder) の内訳を取得
- `/proc/<pid>/status` をポーリングして子プロセスの peak RSS を取得
- RTF = synthesis 時間 / 音声長、xRT = 音声長 / synthesis 時間

計測環境: このリポジトリの開発環境 (CPU バックエンド、F32 VITS + F32 BERT、`noise=0`、`noise_w=0`、`seed=1234`、2 回実行の中央値)。モデルは `jvnv-F1-jp`、BERT は `deberta-v2-large-japanese-char-wwm` です。

| text | 文字数 | 音声長 | threads | synthesis | RTF | xRT | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| short | 9 | 1.67 s | 1 | 13.94 s | 8.35 | 0.12 | 1467 MB |
| short | 9 | 1.67 s | 2 | 7.14 s | 4.28 | 0.23 | 1468 MB |
| short | 9 | 1.67 s | 4 | 3.88 s | 2.32 | 0.43 | 1468 MB |
| short | 9 | 1.67 s | 8 | 2.58 s | 1.54 | 0.65 | 1468 MB |
| medium | 27 | 3.88 s | 1 | 28.14 s | 7.25 | 0.14 | 1523 MB |
| medium | 27 | 3.88 s | 2 | 15.19 s | 3.91 | 0.26 | 1524 MB |
| medium | 27 | 3.88 s | 4 | 8.64 s | 2.23 | 0.45 | 1524 MB |
| medium | 27 | 3.88 s | 8 | 5.36 s | 1.38 | 0.72 | 1524 MB |
| long | 69 | 12.59 s | 1 | 97.53 s | 7.75 | 0.13 | 1767 MB |
| long | 69 | 12.59 s | 2 | 51.17 s | 4.06 | 0.25 | 1767 MB |
| long | 69 | 12.59 s | 4 | 27.70 s | 2.20 | 0.45 | 1768 MB |
| long | 69 | 12.59 s | 8 | 18.20 s | 1.45 | 0.69 | 1768 MB |

モデルロードは別途 約 0.8–1.7 秒かかります。8 threads での内訳例 (long) は、
BERT 約 1.34 秒、VITS 約 16.90 秒 (enc_p 0.15 / sdp+dp 0.07 / flow 3.88 / decoder 12.81) です。

F16 VITS モデル (4 threads) との比較:

| text | dtype | synthesis | RTF | peak RSS |
|---|---|---:|---:|---:|
| short | f32 | 3.88 s | 2.32 | 1468 MB |
| short | f16 | 3.80 s | 2.28 | 1347 MB |
| medium | f32 | 8.64 s | 2.23 | 1524 MB |
| medium | f16 | 7.95 s | 2.05 | 1409 MB |

この環境では F16 はわずかに高速で、peak RSS も約 8% 低くなりました。ただし F16 はモデルや CPU によって速度差が逆転する場合があります。詳細な生データは [benchmarks/results_f32.json](benchmarks/results_f32.json) と [benchmarks/results_f16.json](benchmarks/results_f16.json) にあります。

## 制限事項

- 日本語 JP-Extra のみ動作確認済み
- `assist_text` (補助テキスト)、`given_phone` / `given_tone`、`pitch_scale` / `intonation_scale`、改行分割、ヌルモデル、話者混合は未実装
- OpenJTalk のユーザー辞書は未対応
- GPU バックエンドは未実装 (ggml CPU のみ)
- BERT は `ku-nlp/deberta-v2-large-japanese-char-wwm` の文字トークナイザ構成を前提
- `--dtype f16` はサイズ削減と引き換えに精度が低下する場合があります
- `TTS` インスタンスはスレッドセーフではありません。並列推論する場合はインスタンスを分けてください

## ライセンス

- Style-Bert-VITS2 由来のコード・仕様: GNU Affero General Public License v3.0 (このリポジトリも AGPL-3.0 とします)
- ggml: MIT
- open_jtalk: BSD (HTS Working Group / Nagoya Institute of Technology)
- utf8proc: MIT

モデル本体のライセンスは各モデルの配布元に従ってください。
