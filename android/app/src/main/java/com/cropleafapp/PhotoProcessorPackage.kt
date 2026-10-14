package com.cropleafapp

import com.facebook.react.BaseReactPackage
import com.facebook.react.bridge.NativeModule
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.module.model.ReactModuleInfo
import com.facebook.react.module.model.ReactModuleInfoProvider

class PhotoProcessorPackage : BaseReactPackage() {

    override fun getModule(
        name: String,
        reactContext: ReactApplicationContext
    ): NativeModule? {
        return if (name == PhotoProcessorModule.NAME) {
            PhotoProcessorModule(reactContext)
        } else {
            null
        }
    }

    override fun getReactModuleInfoProvider(): ReactModuleInfoProvider {
        return ReactModuleInfoProvider {
            mapOf(
                PhotoProcessorModule.NAME to ReactModuleInfo(
                    PhotoProcessorModule.NAME,
                    PhotoProcessorModule.NAME,
                    false, // canOverrideExistingModule
                    false, // needsEagerInit
                    false, // isCXXModule
                    true   // isTurboModule
                )
            )
        }
    }
}