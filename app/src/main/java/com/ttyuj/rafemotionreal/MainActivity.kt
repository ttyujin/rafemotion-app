package com.ttyuj.rafemotionreal

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.exifinterface.media.ExifInterface
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.Tensor
import org.pytorch.torchvision.TensorImageUtils
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tanh

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { AppScreen() }
    }
}

data class ResultRow(val label: String, val score: Float)
private enum class DlState { IDLE, DOWNLOADING, OK, ERROR }

private val LABELS = listOf("Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral")

private fun emojiIndexToLabelName(idx: Int): String = when (idx) {
    0 -> "Happiness" // 😀
    1 -> "Sadness"   // 😭
    2 -> "Anger"     // 😡
    3 -> "Neutral"   // 😐
    4 -> "Surprise"  // 😮
    5 -> "Disgust"   // 🤢
    6 -> "Fear"      // 😱
    else -> "Happiness"
}

/** =========================
 *  Head weights (BIN)
 *  Format:
 *  - 8 bytes MAGIC "HEADBIN1"
 *  - int32 inDim, hidden, outDim  (little-endian)
 *  - float32 w1(hidden*inDim), b1(hidden), w2(outDim*hidden), b2(outDim)
 *  ========================= */
private data class HeadWeights(
    val inDim: Int,
    val hidden: Int,
    val outDim: Int,
    val w1: FloatArray,
    val b1: FloatArray,
    val w2: FloatArray,
    val b2: FloatArray
) {
    fun deepCopy(): HeadWeights {
        return HeadWeights(inDim, hidden, outDim, w1.copyOf(), b1.copyOf(), w2.copyOf(), b2.copyOf())
    }
}

private fun readHeadBin(file: File): HeadWeights {
    val bytes = file.readBytes()
    val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

    val magic = ByteArray(8)
    bb.get(magic)
    val magicStr = String(magic, Charsets.US_ASCII)
    require(magicStr == "HEADBIN1") { "Invalid head.bin magic: $magicStr" }

    val inDim = bb.int
    val hidden = bb.int
    val outDim = bb.int

    fun readFloats(n: Int): FloatArray {
        val arr = FloatArray(n)
        for (i in 0 until n) arr[i] = bb.float
        return arr
    }

    val w1 = readFloats(hidden * inDim)
    val b1 = readFloats(hidden)
    val w2 = readFloats(outDim * hidden)
    val b2 = readFloats(outDim)

    return HeadWeights(inDim, hidden, outDim, w1, b1, w2, b2)
}

private fun saveHeadBinAtomic(dir: File, filename: String, hw: HeadWeights) {
    val outFile = File(dir, filename)
    val tmpFile = File(dir, "$filename.tmp")

    val totalFloats = (hw.hidden * hw.inDim) + hw.hidden + (hw.outDim * hw.hidden) + hw.outDim
    val byteSize = 8 + 12 + (totalFloats * 4)

    val bb = ByteBuffer.allocate(byteSize).order(ByteOrder.LITTLE_ENDIAN)
    bb.put("HEADBIN1".toByteArray(Charsets.US_ASCII))
    bb.putInt(hw.inDim)
    bb.putInt(hw.hidden)
    bb.putInt(hw.outDim)

    fun putFloats(arr: FloatArray) { for (v in arr) bb.putFloat(v) }
    putFloats(hw.w1)
    putFloats(hw.b1)
    putFloats(hw.w2)
    putFloats(hw.b2)

    tmpFile.outputStream().use { it.write(bb.array()) }
    if (outFile.exists()) outFile.delete()
    val ok = tmpFile.renameTo(outFile)
    if (!ok) {
        outFile.outputStream().use { it.write(bb.array()) }
        tmpFile.delete()
    }
}

/** =========================
 *  Feature engine (TorchScript Lite)
 *  ========================= */
private class OnDeviceFeatureEngine(
    private val module: Module,
    private val imgSize: Int = 384,
    private val centerRatio: Float = 0.45f
) {
    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std = floatArrayOf(0.229f, 0.224f, 0.225f)

    fun embed(bitmap: Bitmap): FloatArray {
        val cropped = centerCropSquareRatio(bitmap, centerRatio)
        val resized = Bitmap.createScaledBitmap(cropped, imgSize, imgSize, true)

        val inputTensor: Tensor = TensorImageUtils.bitmapToFloat32Tensor(resized, mean, std)
        val out = module.forward(IValue.from(inputTensor)).toTensor()
        val arr = out.dataAsFloatArray

        require(arr.size >= 1024) { "feature output too small: ${arr.size}" }
        return arr.copyOfRange(0, 1024)
    }
}

/** =========================
 *  Head forward + learning (last layer only)
 *  ========================= */
private fun gelu(x: Float): Float {
    val c = 0.044715f
    val sqrt2OverPi = 0.79788456f
    val x3 = x * x * x
    val t = sqrt2OverPi * (x + c * x3)
    return 0.5f * x * (1f + tanh(t))
}

private fun headForward(hw: HeadWeights, x: FloatArray): FloatArray {
    val z1 = FloatArray(hw.hidden)
    val inDim = hw.inDim

    for (i in 0 until hw.hidden) {
        var sum = hw.b1[i]
        val rowBase = i * inDim
        var j = 0
        while (j < inDim) {
            sum += hw.w1[rowBase + j] * x[j]
            j++
        }
        z1[i] = sum
    }

    val a1 = FloatArray(hw.hidden)
    for (i in 0 until hw.hidden) a1[i] = gelu(z1[i])

    val logits = FloatArray(hw.outDim)
    val hidden = hw.hidden
    for (k in 0 until hw.outDim) {
        var sum = hw.b2[k]
        val rowBase = k * hidden
        var i = 0
        while (i < hidden) {
            sum += hw.w2[rowBase + i] * a1[i]
            i++
        }
        logits[k] = sum
    }
    return logits
}

private fun softmax(logits: FloatArray): FloatArray {
    var m = logits[0]
    for (i in 1 until logits.size) m = max(m, logits[i])

    val exps = FloatArray(logits.size)
    var s = 0f
    for (i in logits.indices) {
        val v = exp((logits[i] - m).toDouble()).toFloat()
        exps[i] = v
        s += v
    }
    val out = FloatArray(logits.size)
    val inv = if (s <= 0f) 1f else (1f / s)
    for (i in out.indices) out[i] = exps[i] * inv
    return out
}

private fun topK(probs: FloatArray, k: Int): List<Pair<Int, Float>> {
    val idx = probs.indices.toMutableList()
    idx.sortByDescending { probs[it] }
    return idx.take(k).map { it to probs[it] }
}

/**
 * ✅ 온디바이스 학습: 마지막 레이어(W2,b2)만 업데이트
 */
private fun learnLastLayer(
    hw: HeadWeights,
    x: FloatArray,
    y: Int,
    steps: Int,
    lr: Float
): HeadWeights {
    val w = hw.deepCopy()

    // hidden activation은 W1,b1 고정이면 매 step 동일 → 한번만 계산
    val a1 = FloatArray(w.hidden)
    val inDim = w.inDim
    for (i in 0 until w.hidden) {
        var sum = w.b1[i]
        val rowBase = i * inDim
        var j = 0
        while (j < inDim) {
            sum += w.w1[rowBase + j] * x[j]
            j++
        }
        a1[i] = gelu(sum)
    }

    val hidden = w.hidden
    val outDim = w.outDim

    repeat(max(1, steps)) {
        val logits = FloatArray(outDim)
        for (k in 0 until outDim) {
            var sum = w.b2[k]
            val rowBase = k * hidden
            var i = 0
            while (i < hidden) {
                sum += w.w2[rowBase + i] * a1[i]
                i++
            }
            logits[k] = sum
        }

        val p = softmax(logits)

        // dlogits = p - onehot(y)
        for (k in 0 until outDim) {
            val d = p[k] - (if (k == y) 1f else 0f)
            val rowBase = k * hidden
            var i = 0
            while (i < hidden) {
                w.w2[rowBase + i] -= lr * d * a1[i]
                i++
            }
            w.b2[k] -= lr * d
        }
    }
    return w
}

/**
 * ✅ “학습 정도가 크지 않게” 만들기 핵심:
 * start(기존) → target(학습 결과) 사이를 t만큼만 반영
 * - w1/b1은 그대로 두고
 * - w2/b2만 선형 보간
 */
private fun blendLastLayer(start: HeadWeights, target: HeadWeights, t: Float): HeadWeights {
    val tt = t.coerceIn(0f, 1f)
    val out = start.deepCopy()
    for (i in out.w2.indices) {
        out.w2[i] = start.w2[i] + tt * (target.w2[i] - start.w2[i])
    }
    for (i in out.b2.indices) {
        out.b2[i] = start.b2[i] + tt * (target.b2[i] - start.b2[i])
    }
    return out
}

/** =========================
 *  Bitmap utils (EXIF fix)
 *  ========================= */
private fun rotateBitmapIfNeeded(bmp: Bitmap, orientation: Int): Bitmap {
    val matrix = Matrix()
    when (orientation) {
        ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
        ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
        ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
        else -> return bmp
    }
    return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
}

private fun loadBitmapFromUriFixed(context: Context, uri: Uri): Bitmap {
    val orientation = try {
        context.contentResolver.openInputStream(uri)?.use { input ->
            ExifInterface(input).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL
    } catch (_: Exception) {
        ExifInterface.ORIENTATION_NORMAL
    }

    val bmp = context.contentResolver.openInputStream(uri)?.use { ins ->
        BitmapFactory.decodeStream(ins)
    } ?: throw IOException("Cannot decode bitmap from uri: $uri")

    return rotateBitmapIfNeeded(bmp, orientation)
}

private fun centerCropSquareRatio(src: Bitmap, ratio: Float): Bitmap {
    val r = ratio.coerceIn(0.2f, 1.0f)
    val w = src.width
    val h = src.height
    val side = max(64, (min(w, h) * r).toInt())
    val x1 = max(0, (w - side) / 2)
    val y1 = max(0, (h - side) / 2)
    return Bitmap.createBitmap(src, x1, y1, side, side)
}

/** =========================
 *  Download helper (OkHttp GET)
 *  ========================= */
private fun normalizeBaseUrl(input: String): String {
    var s = input.trim()
    if (s.isEmpty()) return s
    s = s.removeSuffix("/")
    s = s.replace(Regex("/docs/?$"), "")
    s = s.replace(Regex("/health/?$"), "")
    return s.trimEnd('/')
}

private suspend fun downloadToFile(client: OkHttpClient, url: String, outFile: File): Boolean {
    return withContext(Dispatchers.IO) {
        val req = Request.Builder().url(url).get().build()
        client.newCall(req).execute().use { res ->
            if (!res.isSuccessful) return@withContext false
            val body = res.body ?: return@withContext false
            outFile.outputStream().use { fos ->
                body.byteStream().use { ins -> ins.copyTo(fos) }
            }
            outFile.exists() && outFile.length() > 0
        }
    }
}

/** =========================
 *  UI
 *  ========================= */
@Composable
fun AppScreen() {
    val context = androidx.compose.ui.platform.LocalContext.current

    // 다운로드용 서버 URL만 필요 (다운로드 끝나면 서버 꺼도 됨)
    var urlText by remember { mutableStateOf("http://192.168.0.4:8000") }
    var selectedImageUri by remember { mutableStateOf<Uri?>(null) }

    var baseTop3 by remember { mutableStateOf<List<ResultRow>?>(null) }
    var personalTop3 by remember { mutableStateOf<List<ResultRow>?>(null) }
    var isAnalyzing by remember { mutableStateOf(false) }

    val labels = listOf("😀", "😭", "😡", "😐", "😮", "🤢", "😱")
    var selectedLabelIndex by remember { mutableStateOf<Int?>(null) }

    // Learn UI
    var isLearning by remember { mutableStateOf(false) }
    var learnBeforeTop3 by remember { mutableStateOf<List<ResultRow>?>(null) }
    var learnAfterTop3 by remember { mutableStateOf<List<ResultRow>?>(null) }
    var learnSelectedLabelName by remember { mutableStateOf<String?>(null) }
    var learnPBefore by remember { mutableStateOf<Float?>(null) }
    var learnPAfter by remember { mutableStateOf<Float?>(null) }
    var learnDelta by remember { mutableStateOf<Float?>(null) }

    var personalHeadLoaded by remember { mutableStateOf(false) }
    var personalHeadSavedAt by remember { mutableStateOf<String?>(null) }

    val snack = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()

    // OkHttp (다운로드만)
    val client = remember {
        OkHttpClient.Builder()
            .callTimeout(60, TimeUnit.SECONDS)
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .writeTimeout(60, TimeUnit.SECONDS)
            .build()
    }

    // local paths
    val weightsDir = remember { File(context.filesDir, "weights") }
    val featurePtlFile = remember { File(weightsDir, "feature.ptl") }
    val headBinFile = remember { File(weightsDir, "head.bin") }
    val personalHeadBinFile = remember { File(weightsDir, "head_personal.bin") }

    var featureState by remember { mutableStateOf(DlState.IDLE) }
    var headState by remember { mutableStateOf(DlState.IDLE) }

    // 다운로드 직후 바로 true
    val weightsReady =
        (featureState == DlState.OK && headState == DlState.OK) ||
                (featurePtlFile.exists() && featurePtlFile.length() > 0L &&
                        headBinFile.exists() && headBinFile.length() > 0L)

    // On-device engines/weights
    var featureEngine by remember { mutableStateOf<OnDeviceFeatureEngine?>(null) }
    var baseHead by remember { mutableStateOf<HeadWeights?>(null) }
    var personalHead by remember { mutableStateOf<HeadWeights?>(null) }

    // 예측 중복 방지
    var lastPredictedUri by remember { mutableStateOf<Uri?>(null) }

    LaunchedEffect(Unit) {
        if (!weightsDir.exists()) weightsDir.mkdirs()
        featureState = if (featurePtlFile.exists() && featurePtlFile.length() > 0) DlState.OK else DlState.IDLE
        headState = if (headBinFile.exists() && headBinFile.length() > 0) DlState.OK else DlState.IDLE
        personalHeadLoaded = personalHeadBinFile.exists() && personalHeadBinFile.length() > 0
    }

    // weightsReady 되면 엔진/가중치 로드
    LaunchedEffect(weightsReady) {
        if (!weightsReady) {
            featureEngine = null
            baseHead = null
            personalHead = null
            return@LaunchedEffect
        }
        try {
            val m: Module = LiteModuleLoader.load(featurePtlFile.absolutePath)
            featureEngine = OnDeviceFeatureEngine(m, imgSize = 384, centerRatio = 0.45f)
            baseHead = readHeadBin(headBinFile)

            personalHead = if (personalHeadBinFile.exists() && personalHeadBinFile.length() > 0) {
                readHeadBin(personalHeadBinFile)
            } else null

            personalHeadLoaded = personalHead != null
        } catch (e: Exception) {
            featureEngine = null
            baseHead = null
            personalHead = null
            snack.showSnackbar("OnDevice load fail: ${e.message}")
        }
    }

    // 이미지 바뀌면 learn 카드 초기화
    LaunchedEffect(selectedImageUri) {
        learnBeforeTop3 = null
        learnAfterTop3 = null
        learnSelectedLabelName = null
        learnPBefore = null
        learnPAfter = null
        learnDelta = null
        selectedLabelIndex = null
        lastPredictedUri = null
    }

    // gallery picker
    val picker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri ->
        selectedImageUri = uri
    }

    // 이미지 선택 시: 온디바이스 Base + (있으면) Personal 예측
    LaunchedEffect(weightsReady, selectedImageUri, personalHeadLoaded) {
        val uri = selectedImageUri ?: return@LaunchedEffect
        if (!weightsReady) {
            baseTop3 = null
            personalTop3 = null
            snack.showSnackbar("First, please download feature.ptl + head.bin.")
            return@LaunchedEffect
        }
        if (uri == lastPredictedUri) return@LaunchedEffect

        val eng = featureEngine
        val bh = baseHead
        if (eng == null || bh == null) {
            snack.showSnackbar("Engine/Weight load not yet.")
            return@LaunchedEffect
        }

        isAnalyzing = true
        baseTop3 = null
        personalTop3 = null

        try {
            val bmp = withContext(Dispatchers.IO) { loadBitmapFromUriFixed(context, uri) }
            val emb = withContext(Dispatchers.Default) { eng.embed(bmp) }

            val baseProbs = softmax(headForward(bh, emb))
            baseTop3 = topK(baseProbs, 3).map { (i, p) -> ResultRow(LABELS[i], p) }

            val ph = personalHead
            if (ph != null) {
                val personalProbs = softmax(headForward(ph, emb))
                personalTop3 = topK(personalProbs, 3).map { (i, p) -> ResultRow(LABELS[i], p) }
            } else {
                personalTop3 = null
            }

            lastPredictedUri = uri
        } catch (e: Exception) {
            baseTop3 = null
            personalTop3 = null
            snack.showSnackbar("OnDevice predict fail: ${e.message ?: "unknown"}")
        } finally {
            isAnalyzing = false
        }
    }

    suspend fun downloadFeature() {
        val base = normalizeBaseUrl(urlText)
        if (base.isBlank()) { snack.showSnackbar("URL is empty."); return }
        if (!weightsDir.exists()) weightsDir.mkdirs()

        featureState = DlState.DOWNLOADING
        try {
            val ok = downloadToFile(client, "${base}/download/feature.ptl", featurePtlFile)
            featureState = if (ok) DlState.OK else DlState.ERROR
            snack.showSnackbar(if (ok) "feature.ptl download complete (size=${featurePtlFile.length()})" else "feature.ptl download fail")
        } catch (e: Exception) {
            featureState = DlState.ERROR
            snack.showSnackbar("feature error: ${e.message ?: "unknown"}")
        }
    }

    suspend fun downloadHead() {
        val base = normalizeBaseUrl(urlText)
        if (base.isBlank()) { snack.showSnackbar("URL is empty."); return }
        if (!weightsDir.exists()) weightsDir.mkdirs()

        headState = DlState.DOWNLOADING
        try {
            val ok = downloadToFile(client, "${base}/download/head.bin", headBinFile)
            headState = if (ok) DlState.OK else DlState.ERROR
            snack.showSnackbar(if (ok) "head.bin download complete (size=${headBinFile.length()})" else "head.bin download fail")
        } catch (e: Exception) {
            headState = DlState.ERROR
            snack.showSnackbar("head error: ${e.message ?: "unknown"}")
        }
    }

    /**
     * ✅ 여기만 “조금씩 오르게” 수정된 버전
     * - steps/lr를 작게
     * - “이번 Learn에서 p(y)가 증가하는 최대량”을 cap
     * - 수치 이상(NaN/Inf)이면 저장 취소
     */
    suspend fun doLearnOnDevice() {
        val uri = selectedImageUri ?: run { snack.showSnackbar("First, please select picture."); return }
        val idx = selectedLabelIndex ?: run { snack.showSnackbar("First, please select label(imoge)."); return }
        if (!weightsReady) { snack.showSnackbar("First, please  download feature.ptl + head.bin."); return }

        val eng = featureEngine
        val bh = baseHead
        if (eng == null || bh == null) {
            snack.showSnackbar("Engine/Weight load not yet.")
            return
        }

        val labelName = emojiIndexToLabelName(idx)
        val y = LABELS.indexOf(labelName).coerceAtLeast(0)

        // ✅ “조금씩” 기본값 (안전 + 체감)
        val steps = 6          // (기존 12 -> 6)
        val lr = 0.02f         // (기존 0.05 -> 0.02)
        val maxDeltaPerLearn = 0.03f   // ✅ p(y) 는 Learn 1번에 최대 +0.03까지만 증가

        isLearning = true
        learnSelectedLabelName = labelName
        learnBeforeTop3 = null
        learnAfterTop3 = null
        learnPBefore = null
        learnPAfter = null
        learnDelta = null

        try {
            val bmp = withContext(Dispatchers.IO) { loadBitmapFromUriFixed(context, uri) }
            val emb = withContext(Dispatchers.Default) { eng.embed(bmp) }

            // BEFORE: personal 있으면 그걸 기준, 없으면 base 기준
            val cur = (personalHead ?: bh)
            val probsBefore = softmax(headForward(cur, emb))
            val beforeTop = topK(probsBefore, 3).map { (i, p) -> ResultRow(LABELS[i], p) }
            val pBefore = probsBefore[y]

            // 학습 시작점: personal 있으면 이어학습, 없으면 base에서 시작
            val start = (personalHead ?: bh).deepCopy()

            // 1) raw update
            val updatedRaw = withContext(Dispatchers.Default) {
                learnLastLayer(start, emb, y, steps, lr)
            }

            // 2) raw after
            var probsAfter = softmax(headForward(updatedRaw, emb))
            var pAfter = probsAfter[y]

            // ✅ 수치 이상이면 저장 취소
            if (pAfter.isNaN() || pAfter.isInfinite()) {
                snack.showSnackbar("Learn canceled (numerical issue). Try smaller lr/steps.")
                return
            }

            // 3) cap: 이번 Learn에서 너무 많이 오르면, 업데이트를 “부분 반영”으로 줄이기
            val deltaRaw = pAfter - pBefore
            var updatedFinal = updatedRaw

            if (deltaRaw > maxDeltaPerLearn) {
                val t = (maxDeltaPerLearn / deltaRaw).coerceIn(0f, 1f)
                updatedFinal = blendLastLayer(start, updatedRaw, t)

                probsAfter = softmax(headForward(updatedFinal, emb))
                pAfter = probsAfter[y]

                // 혹시 그래도 크면 한 번 더 살짝 줄이기(보험)
                val delta2 = pAfter - pBefore
                if (delta2 > maxDeltaPerLearn) {
                    val t2 = (maxDeltaPerLearn / delta2).coerceIn(0f, 1f)
                    updatedFinal = blendLastLayer(start, updatedFinal, t2)
                    probsAfter = softmax(headForward(updatedFinal, emb))
                    pAfter = probsAfter[y]
                }
            }

            // AFTER UI
            val afterTop = topK(probsAfter, 3).map { (i, p) -> ResultRow(LABELS[i], p) }

            // 저장 + 메모리 반영
            saveHeadBinAtomic(weightsDir, "head_personal.bin", updatedFinal)
            personalHead = updatedFinal
            personalHeadLoaded = true
            val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
            personalHeadSavedAt = ts

            // UI 업데이트
            learnBeforeTop3 = beforeTop
            learnAfterTop3 = afterTop
            learnPBefore = pBefore
            learnPAfter = pAfter
            learnDelta = (pAfter - pBefore)

            // Personal 결과 갱신
            personalTop3 = afterTop

            snack.showSnackbar("OnDevice Learn complete!")
        } catch (e: Exception) {
            snack.showSnackbar("OnDevice Learn fail!: ${e.message ?: "unknown"}")
        } finally {
            isLearning = false
        }
    }

    Scaffold(snackbarHost = { SnackbarHost(snack) }) { pad ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(pad)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            OutlinedTextField(
                value = urlText,
                onValueChange = { urlText = it },
                label = { Text("URL address (download only)") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = { scope.launch { downloadFeature() } },
                    enabled = (featureState != DlState.DOWNLOADING),
                    modifier = Modifier.fillMaxWidth().height(46.dp),
                    shape = RoundedCornerShape(22.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF7B61FF))
                ) {
                    Text(
                        when (featureState) {
                            DlState.OK -> "feature.ptl (downloaded)"
                            DlState.DOWNLOADING -> "feature.ptl downloading..."
                            DlState.ERROR -> "feature.ptl retry"
                            else -> "feature.ptl Connect"
                        },
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Black,
                        color = Color.White
                    )
                }
                if (featureState == DlState.DOWNLOADING) LinearProgressIndicator(modifier = Modifier.fillMaxWidth())

                Button(
                    onClick = { scope.launch { downloadHead() } },
                    enabled = (headState != DlState.DOWNLOADING),
                    modifier = Modifier.fillMaxWidth().height(46.dp),
                    shape = RoundedCornerShape(22.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2ECC71))
                ) {
                    Text(
                        when (headState) {
                            DlState.OK -> "head.bin (downloaded)"
                            DlState.DOWNLOADING -> "head.bin downloading..."
                            DlState.ERROR -> "head.bin retry"
                            else -> "head.bin Connect"
                        },
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Black,
                        color = Color.White
                    )
                }
                if (headState == DlState.DOWNLOADING) LinearProgressIndicator(modifier = Modifier.fillMaxWidth())

                Text(
                    text = if (weightsReady) "✅ weights ready (offline available)" else "⛔ weights not ready",
                    fontWeight = FontWeight.Bold,
                    color = if (weightsReady) Color(0xFF2E7D32) else Color(0xFFB71C1C)
                )

                Text(
                    text = if (personalHeadLoaded) "✅ head_personal.bin loaded" else "⛔ head_personal.bin not found",
                    fontWeight = FontWeight.SemiBold,
                    color = if (personalHeadLoaded) Color(0xFF2E7D32) else Color(0xFF666666),
                    fontSize = 13.sp
                )
                personalHeadSavedAt?.let { Text("saved at: $it", fontSize = 12.sp, color = Color(0xFF666666)) }
            }

            // Image box
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(260.dp)
                    .clip(RoundedCornerShape(16.dp))
                    .background(Color(0xFFE9E9E9))
                    .border(2.dp, Color(0xFF2F80ED), RoundedCornerShape(16.dp)),
                contentAlignment = Alignment.Center
            ) {
                if (selectedImageUri == null) {
                    Text(
                        "Please Select\npicture",
                        textAlign = TextAlign.Center,
                        color = Color(0xFF666666),
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Bold
                    )
                } else {
                    AsyncImage(
                        model = selectedImageUri,
                        contentDescription = "selected image",
                        modifier = Modifier.fillMaxSize().padding(10.dp),
                        contentScale = ContentScale.Fit,
                        alignment = Alignment.Center
                    )
                }
            }

            if (isAnalyzing) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.Center,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                    Spacer(Modifier.width(10.dp))
                    Text("Analyzing (on-device)...", fontSize = 16.sp, fontWeight = FontWeight.Black, color = Color(0xFF2F80ED))
                }
            }

            // 결과: Base vs Personal (둘 다 온디바이스)
            if (baseTop3 != null || personalTop3 != null) {
                Card(modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp)) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Text("On-device: Base vs Personal", fontWeight = FontWeight.Black, fontSize = 16.sp)
                        Spacer(Modifier.height(8.dp))

                        baseTop3?.let {
                            Text("Base (on-device, head.bin)", fontWeight = FontWeight.Bold)
                            MedalResultRow(it)
                        } ?: Text("Base: (none)", color = Color(0xFF777777))

                        Spacer(Modifier.height(10.dp))

                        personalTop3?.let {
                            Text("Personal (on-device, head_personal.bin)", fontWeight = FontWeight.Bold)
                            MedalResultRow(it)
                        } ?: Text("Personal: head_personal.bin none, before Learn", color = Color(0xFF777777))
                    }
                }
            }

            Button(
                onClick = { picker.launch("image/*") },
                modifier = Modifier.fillMaxWidth().height(56.dp),
                shape = RoundedCornerShape(18.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Color.Black)
            ) {
                Text("Select picture", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.Black)
            }

            // Label pills
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 10.dp),
                    horizontalArrangement = Arrangement.SpaceEvenly,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    labels.take(4).forEachIndexed { idx, emoji ->
                        LabelPill(text = emoji, selected = (selectedLabelIndex == idx)) { selectedLabelIndex = idx }
                    }
                }
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 22.dp),
                    horizontalArrangement = Arrangement.SpaceEvenly,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    labels.drop(4).forEachIndexed { i, emoji ->
                        val idx = i + 4
                        LabelPill(text = emoji, selected = (selectedLabelIndex == idx)) { selectedLabelIndex = idx }
                    }
                }
            }

            if (isLearning) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.Center,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                    Spacer(Modifier.width(10.dp))
                    Text("Learning (on-device)...", fontSize = 16.sp, fontWeight = FontWeight.Black, color = Color(0xFF8FD3FF))
                }
            }

            // Before/After card
            if (learnSelectedLabelName != null && (learnBeforeTop3 != null || learnAfterTop3 != null)) {
                Card(modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp)) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Text("Personalization Before → After (on-device)", fontWeight = FontWeight.Black, fontSize = 16.sp)
                        Text("Selected label: $learnSelectedLabelName", fontSize = 13.sp, color = Color(0xFF444444))

                        val pb = learnPBefore
                        val pa = learnPAfter
                        val d = learnDelta
                        if (pb != null && pa != null && d != null) {
                            Spacer(Modifier.height(6.dp))
                            Text(
                                String.format(Locale.US, "p_before=%.6f  →  p_after=%.6f   (Δ=%.6f)", pb, pa, d),
                                fontWeight = FontWeight.Bold
                            )
                        }

                        Spacer(Modifier.height(10.dp))
                        learnBeforeTop3?.let {
                            Text("Before (Top3)", fontWeight = FontWeight.Bold)
                            MedalResultRow(it)
                        }
                        Spacer(Modifier.height(10.dp))
                        learnAfterTop3?.let {
                            Text("After (Top3)", fontWeight = FontWeight.Bold)
                            MedalResultRow(it)
                        }
                    }
                }
            }

            Button(
                onClick = { scope.launch { doLearnOnDevice() } },
                enabled = (selectedLabelIndex != null && selectedImageUri != null && !isLearning && weightsReady),
                modifier = Modifier.width(200.dp).height(58.dp),
                shape = RoundedCornerShape(28.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF8FD3FF))
            ) {
                Text("Learn", fontSize = 26.sp, fontWeight = FontWeight.Black, color = Color.White)
            }

            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun MedalResultRow(top3: List<ResultRow>) {
    val medals = listOf("🥇", "🥈", "🥉")
    Column(modifier = Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        for (i in 0 until minOf(3, top3.size)) {
            ResultRowItem(medal = medals[i], label = top3[i].label, score = top3[i].score)
        }
    }
}

@Composable
private fun ResultRowItem(medal: String, label: String, score: Float) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(Color(0xFFF6F7FB))
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(medal, fontSize = 18.sp)
        Spacer(Modifier.width(10.dp))
        Text(label, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
        Text(String.format(Locale.US, "%.8f", score))
    }
}

@Composable
private fun LabelPill(text: String, selected: Boolean, onClick: () -> Unit) {
    val bg = if (selected) Color(0xFFEAF2FF) else Color.White
    val borderColor = Color(0xFFBDBDBD)

    Button(
        onClick = onClick,
        modifier = Modifier
            .width(80.dp)
            .height(44.dp)
            .border(1.dp, borderColor, RoundedCornerShape(999.dp)),
        shape = RoundedCornerShape(999.dp),
        colors = ButtonDefaults.buttonColors(containerColor = bg, contentColor = Color.Black),
        contentPadding = PaddingValues(0.dp)
    ) {
        Text(text, fontSize = 20.sp)
    }
}
