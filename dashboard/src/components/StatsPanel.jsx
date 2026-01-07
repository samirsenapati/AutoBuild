import React from 'react'
import {
  Activity,
  Gauge,
  Clock,
  Eye,
  Smile,
  RotateCcw,
} from 'lucide-react'

function StatsPanel({ stats, expression }) {
  const formatNumber = (num) => {
    if (num === null || num === undefined) return '--'
    return typeof num === 'number' ? num.toFixed(1) : num
  }

  const getLatencyColor = (latency) => {
    if (!latency) return 'text-slate-400'
    if (latency < 50) return 'text-green-400'
    if (latency < 100) return 'text-yellow-400'
    return 'text-red-400'
  }

  const getFpsColor = (fps) => {
    if (!fps) return 'text-slate-400'
    if (fps >= 25) return 'text-green-400'
    if (fps >= 15) return 'text-yellow-400'
    return 'text-red-400'
  }

  // Convert radians to degrees for head pose
  const radToDeg = (rad) => {
    if (rad === null || rad === undefined) return '--'
    return (rad * 180 / Math.PI).toFixed(1)
  }

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium text-slate-300 flex items-center gap-2">
        <Activity className="w-4 h-4" />
        Performance Stats
      </h3>

      {/* Main stats grid */}
      <div className="grid grid-cols-2 gap-3">
        {/* FPS */}
        <div className="stat-card">
          <div className="flex items-center gap-2 text-slate-400 mb-1">
            <Gauge className="w-4 h-4" />
            <span className="text-xs">FPS</span>
          </div>
          <div className={`text-2xl font-bold ${getFpsColor(stats?.fps)}`}>
            {formatNumber(stats?.fps)}
          </div>
        </div>

        {/* Latency */}
        <div className="stat-card">
          <div className="flex items-center gap-2 text-slate-400 mb-1">
            <Clock className="w-4 h-4" />
            <span className="text-xs">Latency</span>
          </div>
          <div className={`text-2xl font-bold ${getLatencyColor(stats?.latency_ms)}`}>
            {formatNumber(stats?.latency_ms)}
            <span className="text-sm font-normal ml-1">ms</span>
          </div>
        </div>

        {/* Frames Processed */}
        <div className="stat-card col-span-2">
          <div className="flex items-center gap-2 text-slate-400 mb-1">
            <RotateCcw className="w-4 h-4" />
            <span className="text-xs">Frames Processed</span>
          </div>
          <div className="text-xl font-bold text-white">
            {stats?.frames_processed?.toLocaleString() || '--'}
          </div>
        </div>
      </div>

      {/* Head Pose */}
      <div className="bg-slate-800/50 rounded-lg p-4 border border-slate-700">
        <h4 className="text-xs font-medium text-slate-400 mb-3 flex items-center gap-2">
          <Eye className="w-3 h-3" />
          Head Pose
        </h4>

        <div className="grid grid-cols-3 gap-2 text-center">
          <div>
            <div className="text-xs text-slate-500 mb-1">Pitch</div>
            <div className="text-sm font-mono text-white">
              {expression?.head_pose ? radToDeg(expression.head_pose[0]) : '--'}°
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500 mb-1">Yaw</div>
            <div className="text-sm font-mono text-white">
              {expression?.head_pose ? radToDeg(expression.head_pose[1]) : '--'}°
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500 mb-1">Roll</div>
            <div className="text-sm font-mono text-white">
              {expression?.head_pose ? radToDeg(expression.head_pose[2]) : '--'}°
            </div>
          </div>
        </div>

        {/* Visual pose indicator */}
        <div className="mt-3 flex justify-center">
          <div
            className="w-16 h-16 bg-slate-700 rounded-full flex items-center justify-center"
            style={{
              transform: expression?.head_pose
                ? `rotateX(${-expression.head_pose[0] * 30}deg) rotateY(${expression.head_pose[1] * 30}deg) rotateZ(${expression.head_pose[2] * 30}deg)`
                : 'none',
              transition: 'transform 0.1s ease-out',
            }}
          >
            <div className="w-8 h-10 bg-slate-600 rounded-t-full relative">
              <div className="absolute top-3 left-1 w-2 h-1 bg-slate-400 rounded-full" />
              <div className="absolute top-3 right-1 w-2 h-1 bg-slate-400 rounded-full" />
              <div className="absolute bottom-2 left-1/2 -translate-x-1/2 w-3 h-1 bg-slate-500 rounded" />
            </div>
          </div>
        </div>
      </div>

      {/* Expression Status */}
      <div className="bg-slate-800/50 rounded-lg p-4 border border-slate-700">
        <h4 className="text-xs font-medium text-slate-400 mb-3 flex items-center gap-2">
          <Smile className="w-3 h-3" />
          Expression Status
        </h4>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-500">Face Detected</span>
            <div className={`w-2 h-2 rounded-full ${stats?.fps > 0 ? 'bg-green-500' : 'bg-slate-600'}`} />
          </div>
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-500">Expression Tracking</span>
            <div className={`w-2 h-2 rounded-full ${expression ? 'bg-green-500' : 'bg-slate-600'}`} />
          </div>
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-500">Avatar Active</span>
            <div className={`w-2 h-2 rounded-full ${stats?.fps > 0 ? 'bg-green-500' : 'bg-slate-600'}`} />
          </div>
        </div>
      </div>

      {/* Performance Tips */}
      {stats?.latency_ms > 100 && (
        <div className="bg-yellow-500/10 border border-yellow-500/30 rounded-lg p-3">
          <p className="text-xs text-yellow-400">
            <strong>High latency detected.</strong> Try lowering the output resolution or enabling TensorRT acceleration.
          </p>
        </div>
      )}
    </div>
  )
}

export default StatsPanel
