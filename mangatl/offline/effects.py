"""Japanese sound effects and what an English comic draws for them.

An effect is a closed vocabulary, so a table does what a language model does unevenly: the same effect
gets the same word all through a book, and a read that is in the table is a read that was right. OCR
slips on hand-drawn letters are between kana that look alike (ガッ as ハッ, アセ as アカ): a read that
isn't an effect is tried with its look-alikes.
"""

from __future__ import annotations

import re
from itertools import product

# By sense. Several words: effects that come again on a page take turns with them
TABLE = """
ガ WHAM/BAM/THWACK | ガン CLANG/BANG | ガツ THWACK | ガシ GRAB | ガシャ CRASH/CLANK | ガシャン CRASH | ガチャ CLICK/CLACK
ガチャン CLANK | ガラ RATTLE | ガララ RATTLE | ガタ CLATTER | ガタン CLUNK | ガリ SCRATCH/CRUNCH | ガクン SLUMP | ガク SLUMP
ガクガク SHAKE | ガブ CHOMP | ガツガツ MUNCH MUNCH | ガヤガヤ CHATTER | ガーン SHOCK | ガバ BOLT | ギ CREAK/GLARE
ギギ CREAK | ギシ CREAK | ギシギシ CREAK CREAK | ギロ GLARE | ギラ GLINT | ギン CLANG | ギュ SQUEEZE | ギュウ SQUEEZE
ギク FLINCH | ギャア GYAAA | ギリ GRIT | ギリギリ GRIND | グ CLENCH/NGH | ググ NGH | グイ TUG/YANK | グサ STAB
グシャ CRUNCH | グズ SNIFFLE | グスン SNIFF | グス SNIFF | グラ SWAY | グラグラ WOBBLE | グルグル SWIRL | グチャ SQUISH
グチュ SQUELCH | グニャ SQUISH | グゥ SNORE | グー GROWL | グキ CRACK | グビ GULP | ゲホ COUGH | ゲホゲホ COUGH COUGH
ゴ THUD/WHAM | ゴゴ RUMBLE | ゴク GULP | ゴクン GULP | ゴクゴク GLUG GLUG | ゴソ RUSTLE | ゴソゴソ RUSTLE RUSTLE
ゴホ COUGH | ゴホン AHEM | ゴロ RUMBLE | ゴロゴロ RUMBLE | ゴロン ROLL | ゴン BONK | ゴトン CLUNK | ゴト CLUNK | ゴシゴシ SCRUB SCRUB
ザ TMP/SHFF | ザザ SHFFF | ザワ MURMUR | ザワザワ MURMUR MURMUR | ザク SHNK | ザシュ SLASH | ザバ SPLASH | ザパ SPLASH
ザバン SPLASH | ザブ SPLASH | ザブン SPLOOSH | ザン SLASH | ザアア FSSSHH | ザーザー FSSSHH
ジ STARE | ジジ BZZT | ジリ INCH | ジリジリ INCH INCH | ジー STARE | ジャ SPLASH | ジャア SPLAAASH | ジャラ JINGLE | ジャン TA-DA
ジャーン TA-DAA | ジワ SEEP | ジュ SIZZLE | ジュウ SIZZLE | ジュル SLURP | ジョロ TRICKLE | ジロ GLARE | ジロジロ STARE
ズ SLIDE | ズズ SIP/RUMBLE | ズダ THUD | ズドン BOOM | ズバ SLASH | ズル SLIP | ズルズル DRAG | ズキ THROB | ズキン THROB
ズキズキ THROB THROB | ズキュン BA-DUMP | ズシ THUD | ズシン THOOM | ズン THOOM | ズーン GLOOM | ズサ SKID | ズザ SKID
ゼエ HUFF | ゼエゼエ HUFF HUFF | ゾ SHIVER | ゾク SHIVER | ゾクゾク SHIVER | ゾロゾロ SHUFFLE
ダ DASH | ダダ DASH | ダン SLAM/STOMP | ダラ DRIP | ダラダラ DRIP DRIP | ドドド RUMBLE
ド THUD/BAM | ドド RUMBLE | ドン THOOM/BAM | ドーン BOOM | ドカ WHAM | ドカン KABOOM | ドガ WHAM | ドガン BLAM | ドキ BA-DUMP
ドキドキ BA-DUMP BA-DUMP | ドキン BA-DUMP | ドク THROB | ドクン BA-DUMP | ドクドク GUSH | ドゴ WHAM | ドゴン BOOM | ドサ THUMP
ドシ THUD | ドシン THUD | ドス THUNK | ドスン THUD | ドタ STOMP | ドタドタ STOMP STOMP | ドタン THUD | ドタバタ SCRAMBLE | ドバ GUSH
ドボン SPLOOSH | ドヤ SMUG | ドヨ GLOOM | ドロ OOZE | ドンドン BANG BANG | ドーン BOOM | ドオ BOOM | ドオン BOOM
ニ GRIN | ニヤ GRIN | ニヤニヤ GRIN | ニヤリ SMIRK | ニコ SMILE | ニコニコ SMILE | ニタ LEER | ニッコリ BEAM | ニュ POP | ニョキ SPROUT | ニギ GRIP
ヌ LOOM | ヌギ STRIP | ヌル SLICK | ヌルヌル SLICK | ノソ SHUFFLE | ノビ STRETCH
バ FWOOSH/WHOOSH | バン BANG/SLAM | バーン BAAANG | バキ CRACK/SMACK | バキバキ CRACKLE | バサ FLAP | バサバサ FLAP FLAP
バシ SMACK/WHAP | バシャ SPLASH | バシャバシャ SPLASH SPLASH | バタ FLOP | バタバタ FLAIL | バタン SLAM | バタン SLAM | バチ CRACKLE/SMACK
バチバチ CRACKLE | バチン SNAP | バラ SCATTER | バラバラ SCATTER | バリ RIP | バリバリ CRUNCH CRUNCH | バク CHOMP | バクバク POUND POUND
パ FLASH/POP | パア BEAM | パアア SPARKLE | パン CLAP/POP | パキ SNAP | パク CHOMP | パクパク MUNCH MUNCH | パシ CATCH/SMACK
パシャ SNAP/SPLISH | パタ FLAP | パタン SHUT | パタパタ PATTER | パチ BLINK/SNAP | パチパチ CLAP CLAP | パチン SNAP | パラ FLIP | パリ CRUNCH
パリン SHATTER | パリーン SHATTER
ビ ZAP | ビク FLINCH/TWITCH | ビクビク TWITCH TWITCH | ビクン JOLT | ビシ SNAP/POINT | ビチャ SPLAT | ビュ WHOOSH | ビュウ WHOOSH
ビュン ZOOM | ビュウン ZOOOM | ビリ RIP/ZAP | ビリビリ CRACKLE | ビヨン BOING | ビショ SOAKED
ピ BEEP | ピク TWITCH | ピクピク TWITCH TWITCH | ピクン TWITCH | ピシ CRACK | ピシャ SPLASH/SNAP | ピタ STOP/FREEZE | ピチャ DRIP/SPLISH
ピト TOUCH | ピョン HOP | ピョンピョン HOP HOP | ピュ ZIP | ピュウ WHEW | ピュン ZOOM | ピュウン WHOOOOSH | ピリ TENSE | ピリピリ TINGLE
ピンポン DING-DONG | ピカ FLASH | ピコ BLIP | ピン PING
ブ PFFT | ブク BLUB | ブクブク BLUB BLUB | ブシュ SPURT | ブチ SNAP | ブツ SNAP | ブツブツ MUTTER MUTTER | ブル SHUDDER
ブルブル SHIVER | ブルル SHUDDER | ブワ FWOOSH | ブン SWING/SWISH | ブンブン SHAKE SHAKE | ブオ WHOOSH | ブーン VROOM | ブスブス SIZZLE
プ PFFT | プイ HMPH | プク PUFF | プシュ PSHH | プチ SNAP | プニ SQUISH | プニプニ SQUISH SQUISH | プル TREMBLE | プルプル TREMBLE
プルン JIGGLE | プンプン FUME | プカプカ FLOAT
ベ BLEH | ベキ CRACK | ベシ SMACK | ベタ STICK | ベタベタ CLING | ベチャ SPLAT | ベチ SLAP | ベロ LICK | ペコ BOW | ペコペコ BOW BOW
ペタ PAT/FLOP | ペタペタ PAT PAT | ペタン PLOP | ペチ SLAP | ペチペチ SLAP SLAP | ペラ FLIP | ペロ LICK | ペロペロ LICK LICK
ボ POOF/BLAZE | ボウ BLAZE | ボキ CRACK | ボコ THWACK | ボコボコ BUBBLE | ボソ MUMBLE | ボタ DRIP | ボタボタ DRIP DRIP | ボト PLOP | ボフ FWUMP
ボロ CRUMBLE | ボロボロ CRUMBLE | ボン POOF/BOOM | ボーン BOOM | ボー DAZE | ボワ POOF
ポ PLIP/BLUSH | ポイ TOSS | ポカ BONK | ポカン GAPE | ポキ SNAP | ポタ DRIP | ポタポタ DRIP DRIP | ポチ CLICK | ポチャ PLOP | ポツ PLIP
ポト PLOP | ポフ PUFF | ポリ CRUNCH | ポリポリ SCRATCH | ポロ DROP/DRIP | ポロポロ SOB | ポン PAT/POP | ポンポン PAT PAT | ポヨン BOING
カ CLACK/FLASH | カア BLUSH | カアア BLUUUSH | カキ CLINK | カキン CLANG | カサ RUSTLE | カサカサ RUSTLE | カシャ CLICK | カシャン CLINK
カタ CLACK | カタカタ CLACK CLACK | カタン CLUNK | カチ CLICK | カチャ CLINK/CLICK | カチャカチャ CLINK CLINK | カチン CLINK | カツ TAK
カツカツ TAK TAK | カラ ROLL | カラン CLINK | カリカリ SCRIBBLE | カン CLANG | カポン KA-POOON | カパ POP | カク SLUMP | カクカク NOD
キ SCREECH/GLARE | キイ CREAK | キャ EEK | キャア KYAAA | キャアキャア SQUEAL | キュ SQUEAK/SQUEEZE | キュウ SQUEEZE | キュン BA-DUMP
キュンキュン BA-DUMP | キョトン BLINK | キョロ GLANCE | キョロキョロ GLANCE GLANCE | キラ SPARKLE/GLINT | キラキラ SPARKLE SPARKLE
キラン GLINT | キリ STERN | キン CLANG | キーン RIIING | キーンコーン DING-DONG
ク GRR/HEH | クイ TUG/TILT | クウ ZZZ | クク HEH HEH | クシャ CRUMPLE/RUFFLE | クシュン ACHOO | クス GIGGLE | クスクス GIGGLE | クチュ SQUELCH
クチャ SQUISH | クラ DIZZY | クル TURN/SPIN | クルクル SPIN SPIN | クン SNIFF | クンクン SNIFF SNIFF | クワ GLARE
ケホ KOFF | ケホケホ KOFF KOFF | ケラケラ CACKLE | コ TAP | コキ CRACK | コク NOD/GULP | コクコク NOD NOD | コクリ NOD | コクン NOD/GULP
コソ SNEAK | コソコソ SNEAK SNEAK | コツ TAP/TOK | コツコツ TAP TAP | コツン TOK | コト CLUNK | コトン CLUNK | コポ GLUG | コロ ROLL | コロコロ ROLL ROLL
コロン TUMBLE | コン TOK | コンコン KNOCK KNOCK | コホン AHEM
サ FWIP/SWISH | サア FSSSHH | サアア FSSSHH | サク CRUNCH | サササ SCURRY | サラ FLOW/SWISH | サラサラ SWISH SWISH | サワ RUSTLE/GROPE | サワサワ RUSTLE
シ SHH | シイン SILENCE | シーン SILENCE | シン SILENCE | シャ SHING/SWISH | シャア SHOWER | シャキ SHING | シャキン SHING | シャカシャカ SCRUB SCRUB
シュ SWISH/FSSH | シュウ FSSSH | シュン DROOP/FWIP | シュッシュ SPRITZ SPRITZ | シュル SLITHER | シュルル SLITHER | シュタ TMP | シュボ FWOOM
シュパ FWIP | シクシク SOB SOB | ショボン DROOP | ショボ DROOP | シャリ CRUNCH | シトシト DRIZZLE
ス FWIP/SHFF | スウ INHALE/FADE | スウスウ ZZZ | スカ WHIFF | スク STAND | スタ TMP | スタスタ STRIDE | スチャ CLICK | ストン PLOP | スト TMP | スパ SLICE
スポ POP | スポン POP | スヤスヤ ZZZ | スリ RUB | スリスリ NUZZLE | スル SLIP | スルスル SLITHER | スン SNIFF | ズボ THRUST | ソ GENTLY | ソロ SNEAK
タ TAP/DASH | タタ TAP TAP | タタタ PATTER | タタン TA-TMP | タプ JIGGLE | タユン BOUNCE | タラ DRIP | タン TMP
チ TCH | チャプ SPLISH | チャポン PLOP | チャキ CLICK | チャリ JINGLE | チャリン CLINK | チュ SMOOCH | チュウ SMOOCH | チュン CHIRP/ZING
チュンチュン CHIRP CHIRP | チュパ SLURP | チョキ SNIP | チョキチョキ SNIP SNIP | チョン POKE | チラ GLANCE | チラチラ GLANCE GLANCE | チリ SINGE
チリン TINKLE | チロ LICK | チン DING | チク PRICK | チクチク PRICKLE | チクタク TICK TOCK
ツ SHFF | ツウ DRIP | ツル SLIP | ツン POKE/HMPH | ツンツン POKE POKE | ツカツカ STRIDE | テカ SHINE | テクテク TROT TROT | テヘ TEE-HEE | デレ SMITTEN
ト TMP | トト PATTER | トトト PATTER | トク POUR | トクン BA-DUMP | トコトコ TROT TROT | トタトタ PATTER | トス THUP | トプ PLOP | トロ DRIP/OOZE | トン TAP/TMP
トントン TAP TAP | トボトボ TRUDGE
ナデ PAT | ナデナデ PAT PAT | ニャ MEOW | ニャア MEOW | ヌチャ SQUELCH
ハ GASP | ハア HAAH/SIGH | ハアハア HUFF HUFF | ハハ HA HA | ハハハ HA HA HA | ハク HUFF | ハラ FLUTTER | ハラハラ FLUTTER | ハムハム NOM NOM | ハム NOM
ヒ EEK | ヒイ EEEK | ヒク HIC/TWITCH | ヒソヒソ WHISPER WHISPER | ヒソ WHISPER | ヒタ PAT | ヒタヒタ PAT PAT | ヒヤ CHILL | ヒュ FWIP/WHOOSH | ヒュウ WHOOSH | ヒュン ZIP
ヒュウン WHOOOSH | ヒョイ HUP | ヒョコ PEEK | ヒラ FLUTTER | ヒラヒラ FLUTTER | ヒヒ HEE HEE | ヒン NEIGH | ヒーン SOB
フ HEH/FFT | フア YAWN | フウ PHEW/HAAH | フウフウ BLOW BLOW | フフ HEH HEH | フフン HMPH | フイ HMPH | フキ WIPE | フキフキ WIPE WIPE | フニ SQUISH | フニフニ SQUISH SQUISH
フニャ LIMP | フミ STEP | フラ WOBBLE | フラフラ STAGGER | フリ SHAKE | フリフリ WAG WAG | フルフル SHAKE SHAKE | フル QUIVER | フワ FLOAT/FLUFF | フワフワ FLUFFY
フン HMPH | フンフン HUM HUM | フム HMM | フサ FLUFF
ヘ HEH | ヘタ SLUMP | ヘナ SLUMP | ヘナヘナ SLUMP | ヘヘ HEH HEH | ヘラヘラ GRIN | ヘロヘロ WOBBLE | ヘクシュ ACHOO | ヘコ DENT | ホ PHEW | ホウ HOO | ホカホカ STEAM | ホジホジ PICK PICK | ホホ HO HO
ホワ GLOW | ホロ SNIFF | ホロリ SNIFF
マジマジ STARE | ムカ IRK | ムカムカ IRK | ムギュ SQUISH | ムク RISE | ムクリ RISE | ムス SULK | ムズ ITCH | ムズムズ ITCH ITCH | ムニ SQUISH | ムニムニ SQUISH SQUISH | ムニュ SQUISH
ムラムラ THROB | ムフ MM-HM | ムシャムシャ MUNCH MUNCH | ムシャ MUNCH | ムッ HMPH | メキ CRACK | メラ BLAZE | メラメラ BLAZE | メソメソ SOB SOB | モク PUFF | モクモク BILLOW
モグ MUNCH | モグモグ MUNCH MUNCH | モゴモゴ MMPH MMPH | モジモジ FIDGET | モジ FIDGET | モゾ SQUIRM | モゾモゾ SQUIRM SQUIRM | モニュ SQUISH | モミ KNEAD | モミモミ KNEAD KNEAD | モワ STEAM
ユサユサ SHAKE SHAKE | ユサ SHAKE | ユラ SWAY | ユラユラ SWAY SWAY | ヨタ STAGGER | ヨタヨタ STAGGER | ヨロ STAGGER | ヨロヨロ STAGGER | ヨシヨシ THERE, THERE
ワイワイ CHATTER | ワア WAAAH | ワタ FLAIL | ワタワタ FLAIL | ワナワナ TREMBLE | ワクワク THRILL | ワシ GRAB | ワシャ RUFFLE | ワシャワシャ RUFFLE RUFFLE | ワンワン WOOF WOOF | ワン WOOF
アセ SWEAT | アセアセ SWEAT SWEAT | アワ PANIC | アワアワ PANIC | アハ AHA | アハハ AHAHA | イライラ IRK | イラ IRK | イソイソ EAGERLY | ウトウト DOZE | ウト DOZE | ウロウロ PACE
ウズウズ ITCHING | ウネウネ WRIGGLE | ウジュル SQUELCH | エヘ EHEH | エヘヘ EHEHE | エグ SOB | オロオロ FLUSTER | オロ FLUSTER | オドオド FIDGET | ウフフ TEE-HEE | ウフ TEE-HEE
"""

_HIRAGANA = {chr(c): chr(c + 0x60) for c in range(0x3041, 0x3097)}
_SMALL = str.maketrans("ァィゥェォヮ", "アイウエオワ")
_VOWEL = {"ア": "アカガサザタダナハバパマヤャラワァ", "イ": "イキギシジチヂニヒビピミリィ"}
_VOWEL |= {"ウ": "ウクグスズツヅヌフブプムユュルゥ", "エ": "エケゲセゼテデネヘベペメレェ"}
_VOWEL |= {"オ": "オコゴソゾトドノホボポモヨョロヲォ", "ン": "ン"}
# Kana that hand-drawn lettering is misread as
_ALIKE = (
    "カヤセ ハバパガカ サザガ タダクグワケ トドオ ホボポ フブプ ヘベペ ヒビピ シジツヅンソ "
    "キギ ユコロ アマヤ スズヌ テデ オホ ナメ ルレ リソ ゴコ ヨヲ ゲグ ュョャ"
).split()


def _parsed() -> dict[str, tuple[str, ...]]:
    entries = (entry.strip().partition(" ") for entry in re.split(r"[|\n]", TABLE) if entry.strip())
    return {_plain(japanese): tuple(english.split("/")) for japanese, _, english in entries}


def _plain(text: str) -> str:
    """An effect's kana as the table has them: katakana, without the small ッ, marks and hearts, a
    stretched vowel once (ニヤァァ → ニヤア, シュウウウ → シュウ)."""
    kana = "".join(_HIRAGANA.get(ch, ch) for ch in re.sub("[〜～~]", "ー", text))
    kana = re.sub(r"[^ァ-ヺー]|ッ", "", kana).translate(_SMALL)
    out = ""
    for ch in kana:
        if ch == "ー":  # the vowel of the letter before it
            ch = next((v for v, row in _VOWEL.items() if out and out[-1] in row), "")
        if ch in _VOWEL and len(out) > 1 and out[-1] == ch:
            continue
        out += ch
    return out


WORDS = _parsed()


def _forms(plain: str) -> list[str]:
    """An effect as the table may have it: as it is, without the vowel it is stretched by, said twice, once."""
    forms = [plain]  # ("" is in no table)
    if len(plain) > 1 and plain[-1] in _VOWEL and plain[-2] in _VOWEL[plain[-1]]:
        forms.append(plain[:-1])
    for size in range(1, len(plain) // 2 + 1):
        unit = plain[:size]
        if unit * (len(plain) // size) == plain:
            forms += [unit * 3, unit * 2, unit] if len(plain) > 2 * size else [unit]
            break
    return forms


def known(source: str) -> tuple[str, ...] | None:
    """The English of an effect, several to choose from for some; None: it isn't in the table."""
    for plain in (_plain(source), _plain(re.sub("[ー〜～~]", "", source))):  # カポーン: also as カポン
        if found := next((WORDS[form] for form in _forms(plain) if form in WORDS), None):
            return found
    return None


def kana(source: str) -> int:
    """How many letters an effect has (ッ and the long mark tell nothing)."""
    return len(re.sub(r"[ッー]", "", _plain(source)))


def may_be(source: str, alt: str | None) -> list[str]:
    """What a hand-drawn effect may say, going by what the two OCR passes read: the effects in the
    table among these reads and among what looks like them, with the small ッ at the end if it was read."""
    found: dict[str, str] = {}
    for read in filter(None, (source, alt)):
        end = "ッ" if re.search(r"[ッっ]\W*$", read) else ""
        for effect in [*([read] if known(read) else []), *(like + end for like in look_alikes(read))]:
            found.setdefault(_plain(effect), effect)
    return list(found.values())


def look_alikes(source: str) -> list[str]:
    """The effects in the table that a read which is none may have been: one letter of it another that
    looks like it, the same letter wherever it comes again (アカアカ → アセアセ)."""
    plain, found = _plain(source), []
    for ch, group in product(dict.fromkeys(plain), _ALIKE):
        for other in group if ch in group else "":
            if other != ch and known(tried := plain.replace(ch, other)):
                found.append(tried)
    return list(dict.fromkeys(found))


def draws_out(source: str, before: str) -> bool:
    """Whether an effect is only the vowel of the one before it, drawn on: ジャア, then アアア."""
    tail, word = _plain(source), _plain(before)
    vowel = tail[:1]
    return (
        bool(word)
        and vowel in _VOWEL
        and vowel != "ン"
        and set(tail) == {vowel}
        and word[-1] in _VOWEL[vowel]
    )


def in_two(word: str) -> tuple[str, str]:
    """An effect's word over two places, drawn out where they meet: SPLASH → SPLAA, AASH."""
    runs = (
        list(re.finditer(r"([A-Z])\1+", word))
        or list(re.finditer(r"[AEIOU]", word))
        or list(re.finditer("[SZRH]", word))
    )
    if not runs:
        return word, word
    run = max(runs, key=lambda found: found.end() - found.start())
    letter = run[0][0]
    return word[: run.start()] + 2 * letter, 2 * letter + word[run.end() :]
