import React from 'react'
import { Camera, User, Maximize2 } from 'lucide-react'

function VideoPreview({ sourceFrame, avatarFrame, isRunning }) {
  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold text-white">Live Preview</h2>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Source webcam */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm text-slate-400">
              <Camera className="w-4 h-4" />
              <span>Webcam Input</span>
            </div>
            <button className="p-1 hover:bg-slate-700 rounded">
              <Maximize2 className="w-4 h-4 text-slate-400" />
            </button>
          </div>
          <div className="video-frame">
            {sourceFrame ? (
              <img src={sourceFrame} alt="Webcam" />
            ) : (
              <div className="w-full h-full flex items-center justify-center">
                <div className="text-center">
                  <Camera className="w-12 h-12 text-slate-600 mx-auto mb-2" />
                  <p className="text-slate-500 text-sm">
                    {isRunning ? 'Waiting for camera...' : 'Start to see webcam'}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Avatar output */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm text-slate-400">
              <User className="w-4 h-4" />
              <span>Avatar Output</span>
            </div>
            <button className="p-1 hover:bg-slate-700 rounded">
              <Maximize2 className="w-4 h-4 text-slate-400" />
            </button>
          </div>
          <div className="video-frame">
            {avatarFrame ? (
              <img src={avatarFrame} alt="Avatar" />
            ) : (
              <div className="w-full h-full flex items-center justify-center">
                <div className="text-center">
                  <User className="w-12 h-12 text-slate-600 mx-auto mb-2" />
                  <p className="text-slate-500 text-sm">
                    {isRunning ? 'Processing...' : 'Select an avatar to start'}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Combined view */}
      <div className="bg-slate-800 rounded-xl p-4">
        <h3 className="text-sm font-medium text-slate-400 mb-3">Side-by-Side Comparison</h3>
        <div className="flex gap-2 items-center">
          <div className="flex-1 aspect-video bg-slate-900 rounded-lg overflow-hidden">
            {sourceFrame ? (
              <img src={sourceFrame} alt="Source" className="w-full h-full object-cover" />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-slate-600">
                <Camera className="w-8 h-8" />
              </div>
            )}
          </div>
          <div className="text-slate-500 text-2xl font-light">=</div>
          <div className="flex-1 aspect-video bg-slate-900 rounded-lg overflow-hidden">
            {avatarFrame ? (
              <img src={avatarFrame} alt="Avatar" className="w-full h-full object-cover" />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-slate-600">
                <User className="w-8 h-8" />
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

export default VideoPreview
