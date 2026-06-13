<template>
  <div class="inference">
    <el-tabs v-model="activeTab" type="border-card">
      <!-- 图片检测 -->
      <el-tab-pane label="图片检测" name="image">
        <div class="tab-content">
          <div class="upload-section">
            <el-upload
              class="upload-area"
              drag
              :auto-upload="false"
              :on-change="handleImageChange"
              :show-file-list="false"
              accept="image/*"
            >
              <el-icon class="el-icon--upload" :size="48"><UploadFilled /></el-icon>
              <div class="el-upload__text">拖拽图片到此处，或<em>点击上传</em></div>
            </el-upload>

            <div class="upload-preview" v-if="imagePreview">
              <img :src="imagePreview" alt="预览" />
            </div>

            <div class="actions">
              <el-input-number v-model="threshold" :min="0.1" :max="1" :step="0.05" :precision="2" />
              <el-select v-model="modelSize" style="width: 120px; margin-left: 12px">
                <el-option v-for="m in models" :key="m.size" :label="m.name" :value="m.size" />
              </el-select>
              <el-button type="primary" @click="detectImage" :loading="imageLoading" :disabled="!imageFile" style="margin-left: auto">
                开始检测
              </el-button>
            </div>
          </div>

          <div class="result-section">
            <div v-if="imageResult" class="result-area">
              <img :src="imageResult.vis_url" alt="检测结果" class="result-image" />
              <div class="result-stats">
                <el-tag type="success" size="large">检测到 {{ imageResult.result.num_detections }} 个目标</el-tag>
              </div>
              <el-table :data="imageDetections" style="width: 100%; margin-top: 12px" max-height="200">
                <el-table-column prop="class" label="类别" width="120" />
                <el-table-column prop="score" label="置信度" width="100">
                  <template #default="{ row }">{{ (row.score * 100).toFixed(1) }}%</template>
                </el-table-column>
              </el-table>
            </div>
            <el-empty v-else description="上传图片并点击检测" />
          </div>
        </div>
      </el-tab-pane>

      <!-- 视频检测 -->
      <el-tab-pane label="视频检测" name="video">
        <div class="tab-content">
          <div class="upload-section">
            <el-upload
              class="upload-area"
              drag
              :auto-upload="false"
              :on-change="handleVideoChange"
              :show-file-list="false"
              accept="video/*"
            >
              <el-icon class="el-icon--upload" :size="48"><VideoCamera /></el-icon>
              <div class="el-upload__text">拖拽视频到此处，或<em>点击上传</em></div>
            </el-upload>

            <div class="upload-preview" v-if="videoPreview">
              <video :src="videoPreview" controls style="max-width: 100%; max-height: 300px; border-radius: 8px" />
            </div>

            <div class="actions">
              <el-input-number v-model="threshold" :min="0.1" :max="1" :step="0.05" :precision="2" />
              <el-select v-model="modelSize" style="width: 120px; margin-left: 12px">
                <el-option v-for="m in models" :key="m.size" :label="m.name" :value="m.size" />
              </el-select>
              <el-button type="primary" @click="detectVideo" :loading="videoLoading" :disabled="!videoFile" style="margin-left: auto">
                开始检测
              </el-button>
            </div>
          </div>

          <div class="result-section">
            <div v-if="videoResult" class="result-area">
              <video :key="videoResult.video_url" :src="videoResult.video_url" controls style="max-width: 100%; border-radius: 8px" />
              <div class="result-stats" style="margin-top: 12px">
                <el-tag type="success" size="large">检测完成</el-tag>
                <el-button type="primary" link @click="downloadVideo">下载结果</el-button>
              </div>
            </div>
            <el-empty v-else description="上传视频并点击检测" />
          </div>
        </div>
      </el-tab-pane>

      <!-- 摄像头检测 -->
      <el-tab-pane label="摄像头检测" name="camera">
        <div class="tab-content camera-tab">
          <div class="camera-controls">
            <el-select v-model="modelSize" style="width: 120px">
              <el-option v-for="m in models" :key="m.size" :label="m.name" :value="m.size" />
            </el-select>
            <el-input-number v-model="threshold" :min="0.1" :max="1" :step="0.05" :precision="2" style="margin-left: 12px" />

            <el-button v-if="!cameraRunning" type="primary" @click="startCamera" style="margin-left: auto">
              <el-icon><VideoCamera /></el-icon> 开启摄像头
            </el-button>
            <el-button v-else type="danger" @click="stopCamera">
              <el-icon><Close /></el-icon> 停止摄像头
            </el-button>
          </div>

          <div class="camera-view">
            <canvas ref="cameraCanvas" width="640" height="480" v-show="cameraRunning" />
            <div v-if="!cameraRunning" class="camera-placeholder">
              <el-icon :size="64" color="#ccc"><VideoCamera /></el-icon>
              <p>点击上方按钮开启摄像头</p>
            </div>
          </div>

          <div class="camera-stats" v-if="cameraRunning">
            <el-tag>当前检测: {{ cameraDetections.length }} 个目标</el-tag>
            <div class="detection-list" v-if="cameraDetections.length > 0">
              <el-tag v-for="(d, i) in cameraDetections" :key="i" size="small" style="margin: 2px">
                {{ d.class }} ({{ (d.confidence * 100).toFixed(0) }}%)
              </el-tag>
            </div>
          </div>
        </div>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted, computed } from 'vue'
import axios from 'axios'
import { ElMessage } from 'element-plus'

const activeTab = ref('image')
const threshold = ref(0.5)
const modelSize = ref('s')
const models = ref([
  { name: 'YOLOv8n', size: 'n' },
  { name: 'YOLOv8s', size: 's' },
  { name: 'YOLOv8m', size: 'm' },
  { name: 'YOLOv8l', size: 'l' },
  { name: 'YOLOv8x', size: 'x' },
])

// ===== 图片检测 =====
const imageFile = ref(null)
const imagePreview = ref('')
const imageResult = ref(null)
const imageLoading = ref(false)

const imageDetections = computed(() => {
  if (!imageResult.value) return []
  const r = imageResult.value.result
  return r.class_names.map((name, i) => ({
    class: name,
    score: r.scores[i],
  }))
})

const handleImageChange = (file) => {
  imageFile.value = file.raw
  imagePreview.value = URL.createObjectURL(file.raw)
  imageResult.value = null
}

const detectImage = async () => {
  if (!imageFile.value) return
  imageLoading.value = true
  try {
    const formData = new FormData()
    formData.append('file', imageFile.value)
    formData.append('threshold', threshold.value)
    formData.append('model_size', modelSize.value)
    const res = await axios.post('/api/detect/image', formData)
    imageResult.value = res.data
    ElMessage.success('检测完成')
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || '检测失败')
  } finally {
    imageLoading.value = false
  }
}

// ===== 视频检测 =====
const videoFile = ref(null)
const videoPreview = ref('')
const videoResult = ref(null)
const videoLoading = ref(false)

const handleVideoChange = (file) => {
  videoFile.value = file.raw
  videoPreview.value = URL.createObjectURL(file.raw)
  videoResult.value = null
}

const detectVideo = async () => {
  if (!videoFile.value) return
  videoLoading.value = true
  try {
    const formData = new FormData()
    formData.append('file', videoFile.value)
    formData.append('threshold', threshold.value)
    formData.append('model_size', modelSize.value)
    const res = await axios.post('/api/detect/video', formData)
    videoResult.value = res.data
    ElMessage.success('视频检测完成')
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || '视频检测失败')
  } finally {
    videoLoading.value = false
  }
}

const downloadVideo = async () => {
  if (!videoResult.value?.video_url) return
  try {
    const videoUrl = videoResult.value.video_url
    const downloadUrl = videoUrl.replace('/api/video/', '/api/video/download/')
    const res = await axios.get(downloadUrl, { responseType: 'blob' })
    const blob = new Blob([res.data], { type: 'video/mp4' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = videoUrl.split('/').pop() || 'result.mp4'
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  } catch (e) {
    ElMessage.error('下载失败: ' + (e.response?.data?.detail || e.message))
  }
}

// ===== 摄像头检测 =====
const cameraCanvas = ref(null)
const cameraRunning = ref(false)
const cameraDetections = ref([])
let cameraWs = null
let sessionId = null

const startCamera = () => {
  sessionId = Math.random().toString(36).substr(2, 9)
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
  const wsUrl = `${protocol}//${location.host}/ws/camera/${sessionId}`

  cameraWs = new WebSocket(wsUrl)

  cameraWs.onopen = () => {
    cameraRunning.value = true
    cameraWs.send(JSON.stringify({
      model_size: modelSize.value,
      threshold: threshold.value,
      vehicle_only: true,
    }))
  }

  cameraWs.onmessage = (event) => {
    const data = JSON.parse(event.data)
    if (data.error) {
      ElMessage.error(data.error)
      stopCamera()
      return
    }

    // 绘制帧
    const canvas = cameraCanvas.value
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    const img = new Image()
    img.onload = () => {
      canvas.width = img.width
      canvas.height = img.height
      ctx.drawImage(img, 0, 0)
    }
    img.src = 'data:image/jpeg;base64,' + data.frame

    cameraDetections.value = data.detections || []
  }

  cameraWs.onclose = () => {
    cameraRunning.value = false
  }

  cameraWs.onerror = () => {
    ElMessage.error('摄像头连接失败')
    cameraRunning.value = false
  }
}

const stopCamera = () => {
  if (cameraWs) {
    cameraWs.close()
    cameraWs = null
  }
  cameraRunning.value = false
  cameraDetections.value = []

  // 通知后端停止
  if (sessionId) {
    axios.post(`/api/camera/stop/${sessionId}`).catch(() => {})
  }
}

onUnmounted(() => {
  stopCamera()
})
</script>

<style scoped>
.inference {
  height: calc(100vh - 112px);
}
.tab-content {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-height: 500px;
}
.upload-section {
  flex-shrink: 0;
}
.result-section {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
}
.upload-area { width: 100%; }
.upload-preview { margin-top: 12px; text-align: center; }
.upload-preview img { max-width: 100%; max-height: 300px; border-radius: 8px; }
.actions { display: flex; align-items: center; margin-top: 12px; }
.result-image { max-width: 100%; max-height: 400px; border-radius: 8px; }
.result-area { text-align: center; width: 100%; }
.result-stats { margin-top: 12px; display: flex; align-items: center; justify-content: center; gap: 12px; }
.camera-tab { align-items: stretch; }
.camera-controls { display: flex; align-items: center; flex-shrink: 0; }
.camera-view { flex: 1; display: flex; align-items: center; justify-content: center; background: #000; border-radius: 8px; min-height: 400px; }
.camera-view canvas { max-width: 100%; border-radius: 8px; }
.camera-placeholder { text-align: center; color: #999; }
.camera-stats { flex-shrink: 0; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.detection-list { display: flex; flex-wrap: wrap; gap: 4px; }
</style>
