plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.sudokuocr.app"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.sudokuocr.app"
        minSdk = 24
        targetSdk = 34
        versionCode = 5
        versionName = "5.0"

        ndk {
            // Compact arm64-v8a build with zero quality loss.
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            // Full R8 + resource shrinking for minimal commercial APK size
            isMinifyEnabled = true
            isShrinkResources = true
            // Sign with debug key so APK installs directly without a custom keystore
            signingConfig = signingConfigs.getByName("debug")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    packaging {
        jniLibs {
            // Compress native .so libraries inside the APK (cuts download size ~50%+ with zero quality loss)
            useLegacyPackaging = true
            pickFirsts += listOf("lib/**/libc++_shared.so")
        }
        resources {
            excludes += listOf(
                "META-INF/*.kotlin_module",
                "META-INF/AL2.0",
                "META-INF/LGPL2.1",
                "META-INF/DEPENDENCIES",
                "DebugProbesKt.bin"
            )
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.4")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    // Exact same OpenCV version as the Python project (4.10.0)
    implementation("org.opencv:opencv:4.10.0")

    // ONNX Runtime Mobile for exact DigitCNN inference (FP16 model)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.19.2")
}
