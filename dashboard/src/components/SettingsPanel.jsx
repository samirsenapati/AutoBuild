import React, { useState, useEffect } from 'react'
import {
  Camera,
  Monitor,
  Cpu,
  Sliders,
  Save,
  RotateCcw,
} from 'lucide-react'

function SettingsPanel({ settings, onChange }) {
  const [localSettings, setLocalSettings] = useState(settings)
  const [cameras, setCameras] = useState([])
  const [hasChanges, setHasChanges] = useState(false)

  useEffect(() => {
    setLocalSettings(settings)
  }, [settings])

  useEffect(() => {
    // Fetch available cameras
    const fetchCameras = async () => {
      try {
        const res = await fetch('/api/cameras')
        const data = await res.json()
        setCameras(data.cameras)
      } catch (err) {
        console.error('Failed to fetch cameras:', err)
      }
    }
    fetchCameras()
  }, [])

  const handleChange = (key, value) => {
    setLocalSettings((prev) => ({ ...prev, [key]: value }))
    setHasChanges(true)
  }

  const handleSave = () => {
    onChange(localSettings)
    setHasChanges(false)
  }

  const handleReset = () => {
    setLocalSettings(settings)
    setHasChanges(false)
  }

  return (
    <div className="space-y-6 max-w-3xl">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold text-white">Settings</h2>
        {hasChanges && (
          <div className="flex gap-2">
            <button onClick={handleReset} className="btn-secondary flex items-center gap-2">
              <RotateCcw className="w-4 h-4" />
              Reset
            </button>
            <button onClick={handleSave} className="btn-primary flex items-center gap-2">
              <Save className="w-4 h-4" />
              Save Changes
            </button>
          </div>
        )}
      </div>

      {/* Camera Settings */}
      <div className="bg-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-medium text-slate-300 mb-4 flex items-center gap-2">
          <Camera className="w-4 h-4" />
          Camera Settings
        </h3>

        <div className="space-y-4">
          <div>
            <label className="block text-sm text-slate-400 mb-2">Camera Device</label>
            <select
              value={localSettings.camera_id || 0}
              onChange={(e) => handleChange('camera_id', parseInt(e.target.value))}
              className="select w-full"
            >
              {cameras.length > 0 ? (
                cameras.map((cam) => (
                  <option key={cam.id} value={cam.id}>
                    {cam.name} ({cam.width}x{cam.height})
                  </option>
                ))
              ) : (
                <option value={0}>Default Camera</option>
              )}
            </select>
          </div>
        </div>
      </div>

      {/* Output Settings */}
      <div className="bg-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-medium text-slate-300 mb-4 flex items-center gap-2">
          <Monitor className="w-4 h-4" />
          Output Settings
        </h3>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm text-slate-400 mb-2">Output Width</label>
            <select
              value={localSettings.output_width || 1280}
              onChange={(e) => handleChange('output_width', parseInt(e.target.value))}
              className="select w-full"
            >
              <option value={640}>640</option>
              <option value={1280}>1280</option>
              <option value={1920}>1920</option>
            </select>
          </div>

          <div>
            <label className="block text-sm text-slate-400 mb-2">Output Height</label>
            <select
              value={localSettings.output_height || 720}
              onChange={(e) => handleChange('output_height', parseInt(e.target.value))}
              className="select w-full"
            >
              <option value={480}>480</option>
              <option value={720}>720</option>
              <option value={1080}>1080</option>
            </select>
          </div>

          <div>
            <label className="block text-sm text-slate-400 mb-2">Target FPS</label>
            <select
              value={localSettings.target_fps || 30}
              onChange={(e) => handleChange('target_fps', parseInt(e.target.value))}
              className="select w-full"
            >
              <option value={15}>15 FPS</option>
              <option value={24}>24 FPS</option>
              <option value={30}>30 FPS</option>
              <option value={60}>60 FPS</option>
            </select>
          </div>
        </div>
      </div>

      {/* Processing Settings */}
      <div className="bg-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-medium text-slate-300 mb-4 flex items-center gap-2">
          <Cpu className="w-4 h-4" />
          Processing Settings
        </h3>

        <div className="space-y-4">
          <div>
            <label className="block text-sm text-slate-400 mb-2">Transfer Backend</label>
            <select
              value={localSettings.transfer_backend || 'live_portrait'}
              onChange={(e) => handleChange('transfer_backend', e.target.value)}
              className="select w-full"
            >
              <option value="live_portrait">LivePortrait (Recommended)</option>
              <option value="fomm">First Order Motion Model</option>
            </select>
          </div>

          <div>
            <label className="block text-sm text-slate-400 mb-2">
              Expression Smoothing: {((localSettings.smooth_factor || 0.3) * 100).toFixed(0)}%
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={localSettings.smooth_factor || 0.3}
              onChange={(e) => handleChange('smooth_factor', parseFloat(e.target.value))}
              className="w-full"
            />
            <div className="flex justify-between text-xs text-slate-500 mt-1">
              <span>Responsive</span>
              <span>Smooth</span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <input
              type="checkbox"
              id="show_landmarks"
              checked={localSettings.show_landmarks || false}
              onChange={(e) => handleChange('show_landmarks', e.target.checked)}
              className="w-4 h-4 rounded bg-slate-700 border-slate-600 text-primary-500 focus:ring-primary-500"
            />
            <label htmlFor="show_landmarks" className="text-sm text-slate-300">
              Show facial landmarks (debug)
            </label>
          </div>
        </div>
      </div>

      {/* Advanced Settings */}
      <div className="bg-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-medium text-slate-300 mb-4 flex items-center gap-2">
          <Sliders className="w-4 h-4" />
          Advanced Settings
        </h3>

        <div className="space-y-4">
          <div className="p-4 bg-slate-700/50 rounded-lg">
            <h4 className="text-sm font-medium text-slate-300 mb-2">GPU Acceleration</h4>
            <p className="text-xs text-slate-400">
              TensorRT optimization is available for NVIDIA GPUs. Enable for better performance.
            </p>
          </div>

          <div className="p-4 bg-slate-700/50 rounded-lg">
            <h4 className="text-sm font-medium text-slate-300 mb-2">Virtual Camera</h4>
            <p className="text-xs text-slate-400">
              The virtual camera output will appear as "AutoBuild" in video conferencing apps.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

export default SettingsPanel
