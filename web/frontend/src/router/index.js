import { createRouter, createWebHistory } from 'vue-router'
import Dashboard from '../views/Dashboard.vue'
import Inference from '../views/Inference.vue'

const routes = [
  { path: '/', name: 'Dashboard', component: Dashboard },
  { path: '/inference', name: 'Inference', component: Inference },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

export default router
