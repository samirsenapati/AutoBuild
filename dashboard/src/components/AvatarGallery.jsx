import React, { useState, useEffect, useCallback } from 'react'
import {
  Upload,
  Sparkles,
  Check,
  RefreshCw,
  Trash2,
  Download,
  Palette,
} from 'lucide-react'

function AvatarGallery({ onSelect }) {
  const [avatars, setAvatars] = useState([])
  const [selectedAvatar, setSelectedAvatar] = useState(null)
  const [isGenerating, setIsGenerating] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [generateStyle, setGenerateStyle] = useState('realistic')

  // Fetch avatars
  const fetchAvatars = useCallback(async () => {
    try {
      const res = await fetch('/api/avatars')
      const data = await res.json()
      setAvatars(data.avatars)
    } catch (err) {
      console.error('Failed to fetch avatars:', err)
    }
  }, [])

  useEffect(() => {
    fetchAvatars()
  }, [fetchAvatars])

  // Select avatar
  const handleSelect = async (avatar) => {
    try {
      const res = await fetch(`/api/avatars/select/${avatar.name}`, {
        method: 'POST',
      })
      const data = await res.json()
      if (data.success) {
        setSelectedAvatar(avatar.name)
        onSelect?.()
      }
    } catch (err) {
      console.error('Failed to select avatar:', err)
    }
  }

  // Generate new avatar
  const handleGenerate = async () => {
    setIsGenerating(true)
    try {
      const res = await fetch('/api/avatars/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ style: generateStyle }),
      })
      const data = await res.json()
      if (data.success) {
        fetchAvatars()
        // Auto-select the new avatar
        handleSelect({ name: data.name })
      }
    } catch (err) {
      console.error('Failed to generate avatar:', err)
    } finally {
      setIsGenerating(false)
    }
  }

  // Upload avatar
  const handleUpload = async (event) => {
    const file = event.target.files?.[0]
    if (!file) return

    setIsUploading(true)
    try {
      const reader = new FileReader()
      reader.onload = async (e) => {
        const res = await fetch('/api/avatars/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_data: e.target.result,
            name: file.name.replace(/\.[^.]+$/, ''),
          }),
        })
        const data = await res.json()
        if (data.success) {
          fetchAvatars()
        }
        setIsUploading(false)
      }
      reader.readAsDataURL(file)
    } catch (err) {
      console.error('Failed to upload avatar:', err)
      setIsUploading(false)
    }
  }

  const styles = [
    { id: 'realistic', label: 'Realistic', color: 'bg-blue-500' },
    { id: 'artistic', label: 'Artistic', color: 'bg-purple-500' },
    { id: 'cartoon', label: 'Cartoon', color: 'bg-green-500' },
    { id: 'anime', label: 'Anime', color: 'bg-pink-500' },
  ]

  return (
    <div className="space-y-6">
      {/* Header with actions */}
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold text-white">Avatar Gallery</h2>
        <div className="flex items-center gap-3">
          {/* Upload button */}
          <label className="btn-secondary flex items-center gap-2 cursor-pointer">
            <Upload className="w-4 h-4" />
            Upload
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={handleUpload}
              disabled={isUploading}
            />
          </label>

          {/* Refresh button */}
          <button
            onClick={fetchAvatars}
            className="p-2 hover:bg-slate-700 rounded-lg transition-colors"
          >
            <RefreshCw className="w-5 h-5 text-slate-400" />
          </button>
        </div>
      </div>

      {/* Generate new avatar section */}
      <div className="bg-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-medium text-slate-300 mb-4 flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-yellow-400" />
          Generate New Avatar
        </h3>

        <div className="flex flex-wrap items-center gap-4">
          {/* Style selector */}
          <div className="flex gap-2">
            {styles.map((style) => (
              <button
                key={style.id}
                onClick={() => setGenerateStyle(style.id)}
                className={`px-3 py-2 rounded-lg text-sm font-medium transition-all ${
                  generateStyle === style.id
                    ? `${style.color} text-white`
                    : 'bg-slate-700 text-slate-300 hover:bg-slate-600'
                }`}
              >
                {style.label}
              </button>
            ))}
          </div>

          {/* Generate button */}
          <button
            onClick={handleGenerate}
            disabled={isGenerating}
            className="btn-primary flex items-center gap-2"
          >
            {isGenerating ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                Generating...
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                Generate Avatar
              </>
            )}
          </button>
        </div>
      </div>

      {/* Avatar grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-4">
        {avatars.map((avatar) => (
          <div
            key={avatar.name}
            onClick={() => handleSelect(avatar)}
            className={`avatar-card ${selectedAvatar === avatar.name ? 'selected' : ''}`}
          >
            <div className="aspect-square rounded-lg overflow-hidden bg-slate-900 mb-3">
              <img
                src={`/api/avatars/${avatar.name}/image`}
                alt={avatar.name}
                className="w-full h-full object-cover"
              />
            </div>
            <div className="flex items-center justify-between">
              <span className="text-sm text-slate-300 truncate">{avatar.name}</span>
              {selectedAvatar === avatar.name && (
                <Check className="w-4 h-4 text-primary-400" />
              )}
            </div>
          </div>
        ))}

        {/* Empty state */}
        {avatars.length === 0 && (
          <div className="col-span-full text-center py-12">
            <Palette className="w-12 h-12 text-slate-600 mx-auto mb-3" />
            <p className="text-slate-400 mb-4">No avatars yet</p>
            <button onClick={handleGenerate} className="btn-primary">
              Generate Your First Avatar
            </button>
          </div>
        )}
      </div>
    </div>
  )
}

export default AvatarGallery
