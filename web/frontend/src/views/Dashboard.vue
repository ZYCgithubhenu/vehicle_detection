<template>
  <div class="dashboard">
    <el-row :gutter="20">
      <el-col :span="8">
        <el-card shadow="hover" class="stat-card" @click="$router.push('/inference')">
          <div class="stat-icon" style="background: #e6f7ff">
            <el-icon :size="32" color="#1890ff"><Picture /></el-icon>
          </div>
          <div class="stat-info">
            <div class="stat-title">图片检测</div>
            <div class="stat-desc">上传图片进行车辆检测</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="hover" class="stat-card" @click="$router.push('/inference')">
          <div class="stat-icon" style="background: #f6ffed">
            <el-icon :size="32" color="#52c41a"><VideoCamera /></el-icon>
          </div>
          <div class="stat-info">
            <div class="stat-title">视频检测</div>
            <div class="stat-desc">上传视频进行车辆检测</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="hover" class="stat-card" @click="$router.push('/inference')">
          <div class="stat-icon" style="background: #fff7e6">
            <el-icon :size="32" color="#fa8c16"><Camera /></el-icon>
          </div>
          <div class="stat-info">
            <div class="stat-title">摄像头检测</div>
            <div class="stat-desc">实时摄像头车辆检测</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="hover" style="margin-top: 20px">
      <template #header>
        <span>系统信息</span>
      </template>
      <el-descriptions :column="2" border>
        <el-descriptions-item label="设备">{{ status.device?.toUpperCase() || 'CPU' }}</el-descriptions-item>
        <el-descriptions-item label="模型状态">{{ status.model_loaded ? '已加载' : '未加载' }}</el-descriptions-item>
        <el-descriptions-item label="默认模型">YOLOv8s</el-descriptions-item>
        <el-descriptions-item label="支持类别">Car, Truck, Bus, Motorcycle, Bicycle</el-descriptions-item>
      </el-descriptions>
    </el-card>

    <el-card shadow="hover" style="margin-top: 20px">
      <template #header>
        <span>使用说明</span>
      </template>
      <el-steps :active="0" finish-status="success" align-center>
        <el-step title="选择检测模式" description="图片/视频/摄像头" />
        <el-step title="上传文件" description="选择要检测的文件" />
        <el-step title="调整参数" description="设置置信度阈值和模型" />
        <el-step title="查看结果" description="查看检测结果和可视化" />
      </el-steps>
    </el-card>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import axios from 'axios'

const status = ref({})

onMounted(async () => {
  try {
    const res = await axios.get('/api/status')
    status.value = res.data
  } catch (e) {
    console.error(e)
  }
})
</script>

<style scoped>
.stat-card {
  cursor: pointer;
  transition: transform 0.2s;
}
.stat-card:hover {
  transform: translateY(-4px);
}
.stat-card .el-card__body {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 24px;
}
.stat-icon {
  width: 64px;
  height: 64px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.stat-title {
  font-size: 18px;
  font-weight: 600;
  color: #333;
}
.stat-desc {
  font-size: 14px;
  color: #999;
  margin-top: 4px;
}
</style>
