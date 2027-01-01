use crate::{
    code_table::{CodeTable, CodeTableMeta, GenericCodeTable},
    counts::CsrLanguageModel,
    hybrid::HybridLanguageModel,
    quick::{QuickDictionary, QuickEngine},
    NeuralLanguageModel,
};
use jni::{
    objects::{JByteArray, JClass, JFloatArray, JString},
    sys::{jint, jlong, jobject, jstring},
    JNIEnv,
};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicI64, Ordering},
    Arc, Mutex, OnceLock,
};

// Request tokens are independent of inference locks, so cancellation never waits
// behind the model it is trying to interrupt. Removing a token also cancels work
// that has not acquired its engine yet; running calls retain the Arc.
static REQUESTS: OnceLock<Mutex<HashMap<i64, Arc<std::sync::atomic::AtomicBool>>>> = OnceLock::new();
static NEXT_REQUEST: AtomicI64 = AtomicI64::new(1);
fn requests() -> &'static Mutex<HashMap<i64, Arc<std::sync::atomic::AtomicBool>>> {
    REQUESTS.get_or_init(||Mutex::new(HashMap::new()))
}
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_NativeSuggestionRequest_nativeCreate(
    _env:JNIEnv,_class:JClass,
)->jlong {
    let id=NEXT_REQUEST.fetch_add(1,Ordering::Relaxed);
    requests().lock().unwrap().insert(id,Arc::new(std::sync::atomic::AtomicBool::new(false)));id
}
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_NativeSuggestionRequest_nativeCancel(
    _env:JNIEnv,_class:JClass,id:jlong,
) {
    if let Some(token)=requests().lock().unwrap().remove(&id) {token.store(true,Ordering::Release);}
}

fn read_opt_float_array(env: &JNIEnv, arr: &JFloatArray) -> Result<Vec<f32>, String> {
    if arr.is_null() {
        return Ok(Vec::new());
    }
    let len = env.get_array_length(arr).map_err(|e| e.to_string())? as usize;
    if len == 0 || len > 512 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0.0f32; len];
    env.get_float_array_region(arr, 0, &mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_NativeSharedSuggestions_nativeCompose(
    mut env:JNIEnv,_class:JClass,handle:jlong,request:jlong,version:jint,code:JString,left:JString,right:JString,english:jni::sys::jboolean,
    centers:JFloatArray,points:JFloatArray,
)->jstring {
    let result=(||->Result<String,String> {
        let token=requests().lock().map_err(|_|"Request registry poisoned")?.get(&request).cloned().ok_or("Suggestion request cancelled")?;
        let code:String=env.get_string(&code).map_err(|e|e.to_string())?.into();
        let left:String=env.get_string(&left).map_err(|e|e.to_string())?.into();
        let right:String=env.get_string(&right).map_err(|e|e.to_string())?.into();
        let centers_buf=read_opt_float_array(&env,&centers)?;
        let points_buf=read_opt_float_array(&env,&points)?;
        let engine=engines().lock().map_err(|_|"Registry poisoned")?.get(&handle).cloned().ok_or("Closed shared engine")?;
        let mut engine=engine.quick.lock().map_err(|_|"Shared engine poisoned")?;
        if version < 0 || (version != 0 && !engine.has_table(version as u32)) {return Err("Invalid composing request".into());}
        crate::suggestion_request::run(token,||serde_json::to_string(&crate::suggestions::compose_with_touch(&mut engine,version as u32,&code,&left,&right,english!=0,&centers_buf,&points_buf)?).map_err(|e|e.to_string()))
    })();
    match result {
        Ok(json)=>env.new_string(json).map(|s|s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error)=>{let _=env.throw_new("java/lang/IllegalStateException",error);std::ptr::null_mut()}
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_NativeSharedSuggestions_nativePreview(
    mut env: JNIEnv, _class: JClass, handle: jlong, request: jlong, version: jint,
    code: JString, left: JString, right: JString, english: jni::sys::jboolean,
    centers: JFloatArray, points: JFloatArray,
) -> jstring {
    let result = (|| -> Result<String, String> {
        let token = requests().lock().map_err(|_| "Request registry poisoned")?
            .get(&request).cloned().ok_or("Suggestion request cancelled")?;
        let code: String = env.get_string(&code).map_err(|e| e.to_string())?.into();
        let left: String = env.get_string(&left).map_err(|e| e.to_string())?.into();
        let right: String = env.get_string(&right).map_err(|e| e.to_string())?.into();
        let centers_buf = read_opt_float_array(&env, &centers)?;
        let points_buf = read_opt_float_array(&env, &points)?;
        let engine = engines().lock().map_err(|_| "Registry poisoned")?
            .get(&handle).cloned().ok_or("Closed shared engine")?;
        let mut engine = engine.preview.lock().map_err(|_| "Preview engine poisoned")?;
        if version < 0 || (version != 0 && !engine.has_table(version as u32)) { return Err("Invalid preview request".into()); }
        crate::suggestion_request::run(token, || serde_json::to_string(
            &crate::suggestions::preview_with_touch(&mut engine, version as u32, &code, &left, &right, english != 0, &centers_buf, &points_buf)?
        ).map_err(|e| e.to_string()))
    })();
    match result {
        Ok(json) => env.new_string(json).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error) => { let _ = env.throw_new("java/lang/IllegalStateException", error); std::ptr::null_mut() }
    }
}

// Share immutable NN weights, never mutable inference buffers or the Quick lock.
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_NativeSharedSuggestions_nativeBoundary(
    mut env: JNIEnv, _class: JClass, handle: jlong, request: jlong, code: JString, left: JString,
    centers: JFloatArray, points: JFloatArray,
) -> jstring {
    let result = (|| -> Result<String, String> {
        let token = requests().lock().map_err(|_| "Request registry poisoned")?
            .get(&request).cloned().ok_or("Suggestion request cancelled")?;
        let code: String = env.get_string(&code).map_err(|e| e.to_string())?.into();
        let left: String = env.get_string(&left).map_err(|e| e.to_string())?.into();
        let centers_buf = read_opt_float_array(&env, &centers)?;
        let points_buf = read_opt_float_array(&env, &points)?;
        if code.len() > 128 { return Err("English input too long".into()); }
        let engine = engines().lock().map_err(|_| "Registry poisoned")?
            .get(&handle).cloned().ok_or("Closed shared engine")?;
        let mut english = engine.english.lock().map_err(|_| "Shared engine poisoned")?;
        crate::suggestion_request::run(token, || {
            let model = english.neural.as_mut().ok_or("Shared model missing")?;
            serde_json::to_string(&model.english_suggestions_with_coords(&left, &code, 8, &centers_buf, &points_buf, None)?).map_err(|e| e.to_string())
        })
    })();
    match result {
        Ok(json) => env.new_string(json).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error) => { let _ = env.throw_new("java/lang/IllegalStateException", error); std::ptr::null_mut() }
    }
}

struct KeyboardEngines {
    quick: Mutex<QuickEngine>,
    preview: Mutex<QuickEngine>,
    english: Mutex<HybridLanguageModel>,
}
static ENGINES: OnceLock<Mutex<HashMap<i64, Arc<KeyboardEngines>>>> = OnceLock::new();
static NEXT: AtomicI64 = AtomicI64::new(1);
fn engines() -> &'static Mutex<HashMap<i64, Arc<KeyboardEngines>>> {
    ENGINES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// English completion shares Quick's vocabulary and weights, with independent state.
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_SharedLmEnglishEngine_nativeComplete(
    mut env:JNIEnv,_class:JClass,handle:jlong,left:JString,prefix:JString,
) -> jobject {
    let result=(||->Result<Vec<String>,String> {
        let left:String=env.get_string(&left).map_err(|e|e.to_string())?.into();
        let prefix:String=env.get_string(&prefix).map_err(|e|e.to_string())?.into();
        if prefix.len()>128 {return Err("English prefix too long".into());}
        let engine=engines().lock().map_err(|_|"Registry poisoned")?.get(&handle).cloned().ok_or("Closed shared engine")?;
        let mut engine=engine.english.lock().map_err(|_|"Shared engine poisoned")?;
        let model=engine.neural.as_mut().ok_or("Shared model missing")?;
        Ok(model.completions(&left,&prefix,8)?.into_iter().map(|p|p.token).collect())
    })();
    match result {
        Ok(values)=>{
            let array=match env.new_object_array(values.len() as i32,"java/lang/String",jni::objects::JObject::null()) {
                Ok(a)=>a,Err(_)=>return std::ptr::null_mut()
            };
            for (i,value) in values.iter().enumerate() {
                let Ok(s)=env.new_string(value) else {return std::ptr::null_mut();};
                if env.set_object_array_element(&array,i as i32,&s).is_err() {return std::ptr::null_mut();}
                let _=env.delete_local_ref(s);
            }
            array.into_raw()
        },
        Err(error)=>{let _=env.throw_new("java/lang/IllegalStateException",error);std::ptr::null_mut()}
    }
}

/// Typo generation and contextual ranking use the same vocabulary/weights as Quick.
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_SharedLmEnglishEngine_nativeSuggest(
    mut env:JNIEnv,_class:JClass,handle:jlong,left:JString,typed:JString,centers:JFloatArray,points:JFloatArray,
) -> jstring {
    let result=(||->Result<String,String> {
        let left:String=env.get_string(&left).map_err(|e|e.to_string())?.into();
        let typed:String=env.get_string(&typed).map_err(|e|e.to_string())?.into();
        let centers_buf=read_opt_float_array(&env,&centers)?;
        let points_buf=read_opt_float_array(&env,&points)?;
        let engine=engines().lock().map_err(|_|"Registry poisoned")?.get(&handle).cloned().ok_or("Closed shared engine")?;
        let mut engine=engine.english.lock().map_err(|_|"Shared engine poisoned")?;
        let model=engine.neural.as_mut().ok_or("Shared model missing")?;
        serde_json::to_string(&model.english_suggestions_with_coords(&left,&typed,8,&centers_buf,&points_buf,None)?).map_err(|e|e.to_string())
    })();
    match result {
        Ok(json)=>env.new_string(json).map(|s|s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error)=>{let _=env.throw_new("java/lang/IllegalStateException",error);std::ptr::null_mut()}
    }
}

/// Exact-Bayes previous-word reconsideration using calibrated 9-feature right-context acceptance.
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_SharedLmEnglishEngine_nativeReconsider(
    mut env:JNIEnv,_class:JClass,handle:jlong,left:JString,typed:JString,right:JString,centers:JFloatArray,points:JFloatArray,
) -> jstring {
    let result=(||->Result<String,String> {
        let left:String=env.get_string(&left).map_err(|e|e.to_string())?.into();
        let typed:String=env.get_string(&typed).map_err(|e|e.to_string())?.into();
        let right:String=env.get_string(&right).map_err(|e|e.to_string())?.into();
        let centers_buf=read_opt_float_array(&env,&centers)?;
        let points_buf=read_opt_float_array(&env,&points)?;
        let engine=engines().lock().map_err(|_|"Registry poisoned")?.get(&handle).cloned().ok_or("Closed shared engine")?;
        let mut engine=engine.english.lock().map_err(|_|"Shared engine poisoned")?;
        let model=engine.neural.as_mut().ok_or("Shared model missing")?;
        serde_json::to_string(&model.reconsider_english_with_coords(&left,&typed,&right,8,&centers_buf,&points_buf,None)?).map_err(|e|e.to_string())
    })();
    match result {
        Ok(json)=>env.new_string(json).map(|s|s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error)=>{let _=env.throw_new("java/lang/IllegalStateException",error);std::ptr::null_mut()}
    }
}

/// Screen-invariant English swipe decoding fused with the shared CNN language model.
/// `shift_mode`: 0 = Lower (auto-cap on), 1 = Shifted, 2 = CapsLock, 3 = Lower (auto-cap off).
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_SharedLmEnglishEngine_nativeSwipe(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    left: JString,
    centers: JFloatArray,
    points: JFloatArray,
    shift_mode: jint,
) -> jstring {
    let result = (|| -> Result<String, String> {
        let left: String = env.get_string(&left).map_err(|e| e.to_string())?.into();
        let centers_len = env.get_array_length(&centers).map_err(|e| e.to_string())? as usize;
        if centers_len != 52 {
            return Err(format!("Expected 52 key center floats, got {centers_len}"));
        }
        let points_len = env.get_array_length(&points).map_err(|e| e.to_string())? as usize;
        if points_len < 6 || points_len % 3 != 0 || points_len > 3 * 4096 {
            return Err(format!("Invalid swipe point buffer length: {points_len}"));
        }
        let mut centers_buf = vec![0f32; centers_len];
        env.get_float_array_region(&centers, 0, &mut centers_buf)
            .map_err(|e| e.to_string())?;
        let mut points_buf = vec![0f32; points_len];
        env.get_float_array_region(&points, 0, &mut points_buf)
            .map_err(|e| e.to_string())?;

        let encoder = crate::swipe::SwipeEncoder::embedded()?;
        let engine = engines()
            .lock()
            .map_err(|_| "Registry poisoned")?
            .get(&handle)
            .cloned()
            .ok_or("Closed shared engine")?;
        let mut engine = engine.english.lock().map_err(|_| "Shared engine poisoned")?;
        let model = engine.neural.as_mut().ok_or("Shared model missing")?;
        let force_cap = shift_mode == 1;
        let caps_lock = shift_mode == 2;
        let auto_cap = shift_mode != 3;
        let cfg = crate::swipe::SwipeDecodeConfig::default();
        let candidates = model.swipe_suggestions(
            &encoder,
            &left,
            &points_buf,
            &centers_buf,
            force_cap,
            caps_lock,
            auto_cap,
            &cfg,
            8,
        )?;
        serde_json::to_string(&candidates).map_err(|e| e.to_string())
    })();
    match result {
        Ok(json) => env
            .new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut()),
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalStateException", error);
            std::ptr::null_mut()
        }
    }
}

pub(crate) fn mixed_candidate_order(handle: i64, left: &str, right: &str, words: &[String], observed: &str) -> Option<Vec<usize>> {
    let engine = engines().lock().ok()?.get(&handle)?.clone();
    let mut engine = engine.english.lock().ok()?;
    crate::quick::rank_mixed(&mut engine, left, right, words, observed).ok()
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_english_SharedLmEnglishEngine_nativeRank(
    mut env:JNIEnv,_class:JClass,handle:jlong,left:JString,right:JString,words:jni::objects::JObjectArray,observed:JString,
) -> jstring {
    let result=(||->Result<String,String> {
        let left:String=env.get_string(&left).map_err(|e|e.to_string())?.into();
        let right:String=env.get_string(&right).map_err(|e|e.to_string())?.into();
        let observed:String=env.get_string(&observed).map_err(|e|e.to_string())?.into();
        let n=env.get_array_length(&words).map_err(|e|e.to_string())?;
        if n>128 {return Err("Too many candidates".into());}
        let mut candidates=Vec::new();
        for i in 0..n {
            let value=JString::from(env.get_object_array_element(&words,i).map_err(|e|e.to_string())?);
            candidates.push(env.get_string(&value).map_err(|e|e.to_string())?.into());
            env.delete_local_ref(value).map_err(|e|e.to_string())?;
        }
        let order=mixed_candidate_order(handle,&left,&right,&candidates,&observed).ok_or("Shared model unavailable")?;
        serde_json::to_string(&order).map_err(|e|e.to_string())
    })();
    match result {
        Ok(json)=>env.new_string(json).map(|s|s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error)=>{let _=env.throw_new("java/lang/IllegalStateException",error);std::ptr::null_mut()}
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativeLanguageEvidence(
    mut env: JNIEnv, _class: JClass, handle: jlong, code: JString, left: JString, right: JString, chinese: JString,
) -> jstring {
    let result = (|| -> Result<String, String> {
        let code: String = env.get_string(&code).map_err(|e| e.to_string())?.into();
        let left: String = env.get_string(&left).map_err(|e| e.to_string())?.into();
        let right: String = env.get_string(&right).map_err(|e| e.to_string())?.into();
        let chinese: String = env.get_string(&chinese).map_err(|e| e.to_string())?.into();
        let engine = engines().lock().map_err(|_| "Registry poisoned")?.get(&handle).cloned().ok_or("Closed Quick engine")?;
        let result = engine.quick.lock().map_err(|_| "Quick engine poisoned")?.language_evidence(&code, &left, &right, &chinese)?;
        serde_json::to_string(&result).map_err(|e| e.to_string())
    })();
    match result {
        Ok(json) => env.new_string(json).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error) => { let _ = env.throw_new("java/lang/IllegalStateException", error); std::ptr::null_mut() }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativeCreate(
    mut env: JNIEnv,
    _class: JClass,
    three: JByteArray,
    five: JByteArray,
    neural: JByteArray,
    counts: JByteArray,
    labels: JByteArray,
) -> jlong {
    let result = (|| -> Result<KeyboardEngines, String> {
        let three = env.convert_byte_array(three).map_err(|e| e.to_string())?;
        let five = env.convert_byte_array(five).map_err(|e| e.to_string())?;
        let neural = env.convert_byte_array(neural).map_err(|e| e.to_string())?;
        let counts = env.convert_byte_array(counts).map_err(|e| e.to_string())?;
        let labels = env.convert_byte_array(labels).map_err(|e| e.to_string())?;
        let labels: Vec<_> = std::str::from_utf8(&labels)
            .map_err(|e| e.to_string())?
            .lines()
            .map(|s| s.trim_end().to_owned())
            .collect();
        let make_lm = || -> Result<HybridLanguageModel, String> {
            // CNN construction reuses Arc<Weights>; only caches/buffers are private.
            let model = if neural.is_empty() { None } else {
                Some(NeuralLanguageModel::from_bytes(&neural)?)
            };
            let counts = if counts.is_empty() || model.as_ref()
                .map(|m| m.minimum_context_tokens() == 0).unwrap_or(false) {
                None
            } else { Some(CsrLanguageModel::parse(&counts)?) };
            HybridLanguageModel::with_neural(model, counts, &labels)
        };
        let three = QuickDictionary::from_bytes(&three, 3)?;
        let five = QuickDictionary::from_bytes(&five, 5)?;
        Ok(KeyboardEngines {
            preview: Mutex::new(QuickEngine::new(three.clone(), five.clone(), make_lm()?)),
            quick: Mutex::new(QuickEngine::new(
                three,
                five,
                make_lm()?,
            )),
            english: Mutex::new(make_lm()?),
        })
    })();
    match result {
        Ok(engine) => {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut registry) = engines().lock() {
                registry.insert(id, Arc::new(engine));
                id
            } else {
                0
            }
        }
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", error);
            0
        }
    }
}
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativeCandidates(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    version: jint,
    code: JString,
    left: JString,
    right: JString,
    preview: jni::sys::jboolean,
) -> jobject {
    let result = (|| -> Result<Vec<String>, String> {
        let code: String = env.get_string(&code).map_err(|e| e.to_string())?.into();
        let left: String = env.get_string(&left).map_err(|e| e.to_string())?.into();
        let right: String = env.get_string(&right).map_err(|e| e.to_string())?.into();
        let engine = engines()
            .lock()
            .map_err(|_| "Registry poisoned")?
            .get(&handle)
            .cloned()
            .ok_or("Closed Quick engine")?;
        let mut guard = engine.quick.lock().map_err(|_| "Quick engine poisoned")?;
        if preview != 0 {
            guard.preview_candidates(version as u32, &code, &left, &right)
        } else {
            guard.candidates(version as u32, &code, &left, &right)
        }
    })();
    match result {
        Ok(strings) => {
            let array = match env.new_object_array(
                strings.len() as i32,
                "java/lang/String",
                jni::objects::JObject::null(),
            ) {
                Ok(v) => v,
                Err(_) => return std::ptr::null_mut(),
            };
            for (i, s) in strings.iter().enumerate() {
                let s = match env.new_string(s) {
                    Ok(s) => s,
                    Err(_) => return std::ptr::null_mut(),
                };
                if env.set_object_array_element(&array, i as i32, &s).is_err() {
                    return std::ptr::null_mut();
                }
                let _ = env.delete_local_ref(s);
            }
            array.into_raw()
        }
        Err(e) => {
            let _ = env.throw_new("java/lang/IllegalStateException", e);
            std::ptr::null_mut()
        }
    }
}
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativePredictions(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    left: JString,
    right: JString,
    limit: jint,
) -> jobject {
    let result = (|| -> Result<Vec<String>, String> {
        let left: String = env.get_string(&left).map_err(|e| e.to_string())?.into();
        let right: String = env.get_string(&right).map_err(|e| e.to_string())?.into();
        let engine = engines()
            .lock()
            .map_err(|_| "Registry poisoned")?
            .get(&handle)
            .cloned()
            .ok_or("Closed Quick engine")?;
        let mut guard = engine.quick.lock().map_err(|_| "Quick engine poisoned")?;
        let (_, predictions) = guard
            .lm
            .predict(&left, &right, limit.clamp(0, 100) as usize)?;
        Ok(predictions.into_iter().map(|p| p.token).collect())
    })();
    match result {
        Ok(strings) => {
            let Ok(array) = env.new_object_array(
                strings.len() as i32,
                "java/lang/String",
                jni::objects::JObject::null(),
            ) else {
                return std::ptr::null_mut();
            };
            for (i, text) in strings.iter().enumerate() {
                let Ok(s) = env.new_string(text) else {
                    return std::ptr::null_mut();
                };
                if env.set_object_array_element(&array, i as i32, &s).is_err() {
                    return std::ptr::null_mut();
                }
                let _ = env.delete_local_ref(s);
            }
            array.into_raw()
        }
        Err(e) => {
            let _ = env.throw_new("java/lang/IllegalStateException", e);
            std::ptr::null_mut()
        }
    }
}
#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativeRegisterTable(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    table_id: jint,
    data: JByteArray,
    meta_json: JString,
) -> jni::sys::jboolean {
    let result = (|| -> Result<(), String> {
        if table_id <= 0 {
            return Err("Table ID must be positive".into());
        }
        let bytes = env.convert_byte_array(data).map_err(|e| e.to_string())?;
        let meta_str: String = env.get_string(&meta_json).map_err(|e| e.to_string())?.into();
        let meta: CodeTableMeta = if meta_str.trim().is_empty() {
            CodeTableMeta::default()
        } else {
            serde_json::from_str(&meta_str).map_err(|e| format!("Invalid table metadata JSON: {e}"))?
        };
        let table = CodeTable::Generic(GenericCodeTable::from_bytes(&bytes, meta)?);
        let engine = engines()
            .lock()
            .map_err(|_| "Registry poisoned")?
            .get(&handle)
            .cloned()
            .ok_or("Closed Quick engine")?;
        engine
            .quick
            .lock()
            .map_err(|_| "Quick engine poisoned")?
            .register_table(table_id as u32, table.clone());
        engine
            .preview
            .lock()
            .map_err(|_| "Preview engine poisoned")?
            .register_table(table_id as u32, table);
        Ok(())
    })();
    match result {
        Ok(()) => 1,
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", error);
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativeRegisterTableFd(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    table_id: jint,
    fd: jint,
    offset: jlong,
    length: jlong,
    meta_json: JString,
) -> jni::sys::jboolean {
    let result = (|| -> Result<(), String> {
        if table_id <= 0 {
            return Err("Table ID must be positive".into());
        }
        if fd < 0 || offset < 0 || length <= 0 {
            return Err("Invalid table file descriptor range".into());
        }
        let meta_str: String = env.get_string(&meta_json).map_err(|e| e.to_string())?.into();
        let meta: CodeTableMeta = if meta_str.trim().is_empty() {
            CodeTableMeta::default()
        } else {
            serde_json::from_str(&meta_str).map_err(|e| format!("Invalid table metadata JSON: {e}"))?
        };
        #[cfg(unix)]
        let table = CodeTable::Generic(GenericCodeTable::from_fd(
            fd,
            offset as u64,
            length as usize,
            meta,
        )?);
        #[cfg(not(unix))]
        let table: CodeTable = return Err("mmap FD registration is only supported on Unix".into());
        let engine = engines()
            .lock()
            .map_err(|_| "Registry poisoned")?
            .get(&handle)
            .cloned()
            .ok_or("Closed Quick engine")?;
        engine
            .quick
            .lock()
            .map_err(|_| "Quick engine poisoned")?
            .register_table(table_id as u32, table.clone());
        engine
            .preview
            .lock()
            .map_err(|_| "Preview engine poisoned")?
            .register_table(table_id as u32, table);
        Ok(())
    })();
    match result {
        Ok(()) => 1,
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", error);
            0
        }
    }
}

static OPENCC_ENGINES: OnceLock<Mutex<HashMap<i64, Arc<crate::opencc::OpenCcEngine>>>> = OnceLock::new();
static NEXT_OPENCC: AtomicI64 = AtomicI64::new(1);
fn opencc_engines() -> &'static Mutex<HashMap<i64, Arc<crate::opencc::OpenCcEngine>>> {
    OPENCC_ENGINES.get_or_init(|| Mutex::new(HashMap::new()))
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_opencc_NativeOpenCc_nativeCreateFromFd(
    mut env: JNIEnv,
    _class: JClass,
    fd: jint,
    offset: jlong,
    length: jlong,
) -> jlong {
    let result = (|| -> Result<crate::opencc::OpenCcEngine, String> {
        if fd < 0 || offset < 0 || length <= 0 {
            return Err("Invalid OpenCC fd range".into());
        }
        #[cfg(unix)]
        {
            crate::opencc::OpenCcEngine::from_fd(fd, offset as u64, length as usize)
        }
        #[cfg(not(unix))]
        {
            Err("OpenCC mmap requires Unix".into())
        }
    })();
    match result {
        Ok(engine) => {
            let id = NEXT_OPENCC.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut reg) = opencc_engines().lock() {
                reg.insert(id, Arc::new(engine));
                id
            } else {
                0
            }
        }
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", error);
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_opencc_NativeOpenCc_nativeCreateFromBytes(
    mut env: JNIEnv,
    _class: JClass,
    data: JByteArray,
) -> jlong {
    let result = (|| -> Result<crate::opencc::OpenCcEngine, String> {
        let bytes = env.convert_byte_array(data).map_err(|e| e.to_string())?;
        crate::opencc::OpenCcEngine::from_bytes(&bytes)
    })();
    match result {
        Ok(engine) => {
            let id = NEXT_OPENCC.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut reg) = opencc_engines().lock() {
                reg.insert(id, Arc::new(engine));
                id
            } else {
                0
            }
        }
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", error);
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_opencc_NativeOpenCc_nativeConvert(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    text: JString,
    to_simplified: jni::sys::jboolean,
) -> jstring {
    let result = (|| -> Result<String, String> {
        let input: String = env.get_string(&text).map_err(|e| e.to_string())?.into();
        let engine = opencc_engines()
            .lock()
            .map_err(|_| "OpenCC registry poisoned")?
            .get(&handle)
            .cloned()
            .ok_or("Closed OpenCC engine")?;
        Ok(engine.convert(&input, to_simplified != 0))
    })();
    match result {
        Ok(converted) => env.new_string(converted).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalStateException", error);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_opencc_NativeOpenCc_nativeDestroy(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if let Ok(mut reg) = opencc_engines().lock() {
        reg.remove(&handle);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_madeinhk_cantonesevoicekeyboard_quick_NativeQuickEngine_nativeDestroy(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if let Ok(mut registry) = engines().lock() {
        registry.remove(&handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_ranking_does_not_acquire_quick_inference_lock() {
        let dictionary = vec![0; 703 * 4];
        let make_lm = || HybridLanguageModel::with_neural(None, None, &[]).unwrap();
        let engine = Arc::new(KeyboardEngines {
            preview: Mutex::new(QuickEngine::new(
                QuickDictionary::from_bytes(&dictionary, 3).unwrap(),
                QuickDictionary::from_bytes(&dictionary, 5).unwrap(), make_lm(),
            )),
            quick: Mutex::new(QuickEngine::new(
                QuickDictionary::from_bytes(&dictionary, 3).unwrap(),
                QuickDictionary::from_bytes(&dictionary, 5).unwrap(), make_lm(),
            )),
            english: Mutex::new(make_lm()),
        });
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        engines().lock().unwrap().insert(id, engine.clone());
        let occupied = engine.quick.lock().unwrap();
        assert!(engine.english.try_lock().is_ok());
        assert!(engine.preview.try_lock().is_ok());
        // Traverse the production nativeRank registry path on another worker.
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            send.send(mixed_candidate_order(id, "", "", &[], "")).unwrap();
        });
        let result = receive.recv_timeout(std::time::Duration::from_secs(1));
        drop(occupied);
        worker.join().unwrap();
        assert_eq!(result.unwrap(), Some(vec![]));
        engines().lock().unwrap().remove(&id);
        assert_eq!(mixed_candidate_order(id, "", "", &[], ""), None);
    }
}
