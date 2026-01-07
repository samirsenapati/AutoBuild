import React, { useState, useEffect, useRef, useCallback } from 'react'
import {
  Play,
  Pause,
  Settings,
  Camera,
  User,
  Activity,
  RefreshCw,
  Upload,
  Sparkles,
  Monitor,
  Cpu,
  Gauge,
  Eye,
  Smile,
} from 'lucide-react'

// Components
import VideoPreview from './components/VideoPreview'
import AvatarGallery from './components/AvatarGallery'
import SettingsPanel from './components/SettingsPanel'
import StatsPanel from './components/StatsPanel'

function App() {
  const [activeTab, setActiveTab] = useState('preview')
  const [isRunning, setIsRunning] = useState(false)
  const [status, setStatus] = useState(null)
  const [settings, setSettings] = useState({})
  const [stats, setStats] = useState(null)
  const [sourceFrame, setSourceFrame] = useState(null)
  const [avatarFrame, setAvatarFrame] = useState(null)
  const [expression, setExpression] = useState(null)
  const wsRef = useRef(null)

  // Fetch status
  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/status')
      const data = await res.json()
      setStatus(data)
      setIsRunning(data.running)
      if (data.stats) {
        setStats(data.stats)
      }
    } catch (err) {
      console.error('Failed to fetch status:', err)
    }
  }, [])

  // Fetch settings
  const fetchSettings = useCallback(async () => {
    try {
      const res = await fetch('/api/settings')
      const data = await res.json()
      setSettings(data)
    } catch (err) {
      console.error('Failed to fetch settings:', err)
    }
  }, [])

  // Initialize
  useEffect(() => {
    fetchStatus()
    fetchSettings()
    const interval = setInterval(fetchStatus, 2000)
    return () => clearInterval(interval)
  }, [fetchStatus, fetchSettings])

  // WebSocket connection for video streaming
  useEffect(() => {
    if (!isRunning) {
      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
      return
    }

    const wsUrl = `ws://${window.location.host}/ws/video`
    const ws = new WebSocket(wsUrl)

    ws.onopen = () => {
      console.log('WebSocket connected')
    }

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)

        if (data.source) {
          setSourceFrame(`data:image/jpeg;base64,${data.source}`)
        }
        if (data.avatar) {
          setAvatarFrame(`data:image/jpeg;base64,${data.avatar}`)
        }
        if (data.stats) {
          setStats(data.stats)
        }
        if (data.expression) {
          setExpression(data.expression)
        }
      } catch (err) {
        console.error('WebSocket message error:', err)
      }
    }

    ws.onerror = (err) => {
      console.error('WebSocket error:', err)
    }

    ws.onclose = () => {
      console.log('WebSocket disconnected')
    }

    wsRef.current = ws

    return () => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.close()
      }
    }
  }, [isRunning])

  // Start pipeline
  const handleStart = async () => {
    try {
      const res = await fetch('/api/pipeline/start', { method: 'POST' })
      const data = await res.json()
      if (data.success) {
        setIsRunning(true)
      }
    } catch (err) {
      console.error('Failed to start pipeline:', err)
    }
  }

  // Stop pipeline
  const handleStop = async () => {
    try {
      const res = await fetch('/api/pipeline/stop', { method: 'POST' })
      const data = await res.json()
      if (data.success) {
        setIsRunning(false)
        setSourceFrame(null)
        setAvatarFrame(null)
      }
    } catch (err) {
      console.error('Failed to stop pipeline:', err)
    }
  }

  // Update settings
  const handleSettingsChange = async (newSettings) => {
    try {
      const res = await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(newSettings),
      })
      const data = await res.json()
      if (data.success) {
        setSettings(data.settings)
      }
    } catch (err) {
      console.error('Failed to update settings:', err)
    }
  }

  const tabs = [
    { id: 'preview', label: 'Live Preview', icon: Monitor },
    { id: 'avatars', label: 'Avatars', icon: User },
    { id: 'settings', label: 'Settings', icon: Settings },
  ]

  return (
    <div className="min-h-screen bg-slate-900">
      {/* Header */}
      <header className="bg-slate-800 border-b border-slate-700 px-6 py-4">
        <div className="flex items-center justify-between max-w-7xl mx-auto">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gradient-to-br from-primary-500 to-purple-600 rounded-xl flex items-center justify-center">
              <Sparkles className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-white">AutoBuild</h1>
              <p className="text-sm text-slate-400">AI Avatar System</p>
            </div>
          </div>

          <div className="flex items-center gap-4">
            {/* Status indicator */}
            <div className="flex items-center gap-2">
              <div
                className={`w-2 h-2 rounded-full ${
                  isRunning ? 'bg-green-500 animate-pulse' : 'bg-slate-500'
                }`}
              />
              <span className="text-sm text-slate-400">
                {isRunning ? 'Running' : 'Stopped'}
              </span>
            </div>

            {/* Start/Stop button */}
            {isRunning ? (
              <button onClick={handleStop} className="btn-danger flex items-center gap-2">
                <Pause className="w-4 h-4" />
                Stop
              </button>
            ) : (
              <button onClick={handleStart} className="btn-primary flex items-center gap-2">
                <Play className="w-4 h-4" />
                Start
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Navigation tabs */}
      <nav className="bg-slate-800/50 border-b border-slate-700">
        <div className="max-w-7xl mx-auto px-6">
          <div className="flex gap-1">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-4 py-3 text-sm font-medium transition-colors ${
                  activeTab === tab.id
                    ? 'text-primary-400 border-b-2 border-primary-400'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <tab.icon className="w-4 h-4" />
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </nav>

      {/* Main content */}
      <main className="max-w-7xl mx-auto px-6 py-6">
        {activeTab === 'preview' && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Video previews */}
            <div className="lg:col-span-2 space-y-6">
              <VideoPreview
                sourceFrame={sourceFrame}
                avatarFrame={avatarFrame}
                isRunning={isRunning}
              />
            </div>

            {/* Stats sidebar */}
            <div className="space-y-6">
              <StatsPanel stats={stats} expression={expression} />
            </div>
          </div>
        )}

        {activeTab === 'avatars' && (
          <AvatarGallery onSelect={fetchStatus} />
        )}

        {activeTab === 'settings' && (
          <SettingsPanel
            settings={settings}
            onChange={handleSettingsChange}
          />
        )}
      </main>
    </div>
  )
}

export default App
