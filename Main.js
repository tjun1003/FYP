/**
 * Node.js Express 服务器 (重构版)
 * 调用持久化的 FastAPI 推理服务，而不是每次都启动 Python 进程
 * 
 * 架构变化:
 * 旧: 前端 -> Node.js -> 启动 Python 进程 -> 加载模型 -> 预测 -> 关闭进程
 * 新: 前端 -> Node.js -> HTTP 请求 -> FastAPI 服务 (模型常驻) -> 预测 -> 返回
 */
const express = require('express');
const cors = require('cors');
const path = require('path');
const { spawn } = require('child_process');
const axios = require('axios');

const app = express();

// 中间件
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, '..'))); // 提供静态文件


// ✅ 新增：让根路径 `/` 直接返回 Backend 外面的 Index.html
app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, '..', 'Index.html'));
});

// 配置：FastAPI 推理服务地址 + 自动启动 Python 推理进程配置
const CONFIG = {
    inferenceServerUrl: process.env.INFERENCE_SERVER_URL || 'http://localhost:8000',
    inferenceServerTimeout: 30000, // 30 秒超时
    // 是否在 Node 启动时自动启动 Python 推理服务 (默认 true)
    autoStartInference: (process.env.AUTO_START_INFERENCE || 'true').toLowerCase() !== 'false',
    // 可配置的 Python 命令 (windows: 'python')
    inferenceCmd: process.env.INFERENCE_CMD || 'python',
    // 传递给 python 的参数; '-u' 可保证 stdout/stderr 不缓冲，便于日志
    inferenceArgs: process.env.INFERENCE_ARGS ? process.env.INFERENCE_ARGS.split(' ') : ['-u', 'Inference.py'],
    // 启动超时时间（毫秒）用于等待 /health 返回 200
    inferenceStartTimeout: parseInt(process.env.INFERENCE_START_TIMEOUT || '30000', 10),
};

// 子进程引用
let inferenceProcess = null;
let inferenceProcessStartedByNode = false;

/**
 * 启动 Python 推理进程（返回 Promise，在推理服务可用或超时后 resolve/reject）
 */
async function startInferenceProcess() {
    if (inferenceProcess) {
        console.log('Inference process already running (child exists)');
        return;
    }

    console.log(`📣 尝试使用命令启动推理服务: ${CONFIG.inferenceCmd} ${CONFIG.inferenceArgs.join(' ')}`);

    // spawn child process in the Backend directory (__dirname)
    inferenceProcess = spawn(CONFIG.inferenceCmd, CONFIG.inferenceArgs, {
        cwd: __dirname,
        env: process.env,
        stdio: ['ignore', 'pipe', 'pipe']
    });
    inferenceProcessStartedByNode = true;

    inferenceProcess.stdout.on('data', (data) => {
        process.stdout.write(`[inference stdout] ${data}`);
    });
    inferenceProcess.stderr.on('data', (data) => {
        process.stderr.write(`[inference stderr] ${data}`);
    });

    inferenceProcess.on('exit', (code, signal) => {
        console.warn(`⚠️ 推理子进程退出，code=${code}, signal=${signal}`);
        // 如果子进程非由 Node 显式停止，则保留日志并不自动重启（可进一步扩展为自动重启策略）
        inferenceProcess = null;
    });

    // 等待 /health 可用或超时
    const startTime = Date.now();
    const timeout = CONFIG.inferenceStartTimeout;

    while (Date.now() - startTime < timeout) {
        // eslint-disable-next-line no-await-in-loop
        const ok = await checkInferenceServer();
        if (ok) {
            console.log('✅ 推理服务已启动并可访问');
            return;
        }
        // eslint-disable-next-line no-await-in-loop
        await new Promise(r => setTimeout(r, 1000));
    }

    // 超时仍未就绪，抛出错误
    throw new Error(`启动推理服务超时 (${timeout} ms)`);
}

/**
 * 停止由 Node 启动的 Python 推理进程（如果存在）
 */
function stopInferenceProcess() {
    if (!inferenceProcess) return;
    try {
        console.log('🛑 正在停止推理子进程...');
        // 优雅终止
        inferenceProcess.kill('SIGTERM');
        // 小延迟后强制杀死（防止僵死）
        setTimeout(() => {
            if (inferenceProcess) {
                try { inferenceProcess.kill('SIGKILL'); } catch (e) {}
                inferenceProcess = null;
            }
        }, 3000);
    } catch (err) {
        console.error('停止推理子进程失败:', err);
    }
}

// ===== 工具函数 =====

/**
 * 检查推理服务是否可用
 */
async function checkInferenceServer() {
    try {
        const response = await axios.get(`${CONFIG.inferenceServerUrl}/health`, {
            timeout: 5000
        });
        return response.status === 200;
    } catch (error) {
        console.error('推理服务不可用:', error.message);
        return false;
    }
}

/**
 * 调用 FastAPI 推理服务进行单文本预测
 */
async function callInferencePredict(text) {
    try {
        const response = await axios.post(
            `${CONFIG.inferenceServerUrl}/predict`,
            { text: text },
            { timeout: CONFIG.inferenceServerTimeout }
        );
        return response.data;
    } catch (error) {
        throw new Error(`推理服务错误: ${error.response?.data?.detail || error.message}`);
    }
}

/**
 * 调用 FastAPI 推理服务进行批量预测
 */
async function callInferencePredictBatch(texts) {
    try {
        const response = await axios.post(
            `${CONFIG.inferenceServerUrl}/predict-batch`,
            { texts: texts },
            { timeout: CONFIG.inferenceServerTimeout }
        );
        return response.data;
    } catch (error) {
        throw new Error(`推理服务错误: ${error.response?.data?.detail || error.message}`);
    }
}

// ===== API 端点 =====

/**
 * GET / - 主页
 */
app.get('/', (req, res) => {
    res.send(`
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>文本分类 API</title>
            <style>
                body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
                h1 { color: #333; }
                .endpoint { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
                code { background: #e0e0e0; padding: 2px 5px; border-radius: 3px; }
                pre { background: #2d2d2d; color: #f8f8f2; padding: 15px; border-radius: 5px; overflow-x: auto; }
            </style>
        </head>
        <body>
            <h1>🤖 MisRoBÆRTa 文本分类 API (重构版)</h1>
            <p><strong>架构：</strong> 前端 → Node.js API → FastAPI 推理服务 (持久化模型)</p>
            
            <div class="endpoint">
                <h2>POST /api/predict</h2>
                <p>预测单个文本</p>
                <pre>
curl -X POST http://localhost:3000/api/predict \\
     -H "Content-Type: application/json" \\
     -d '{"text": "Says the unemployment rate is at 3%"}'
                </pre>
            </div>

            <div class="endpoint">
                <h2>POST /api/predict-batch</h2>
                <p>批量预测</p>
                <pre>
curl -X POST http://localhost:3000/api/predict-batch \\
     -H "Content-Type: application/json" \\
     -d '{"texts": ["text1", "text2"]}'
                </pre>
            </div>

            <div class="endpoint">
                <h2>GET /api/health</h2>
                <p>健康检查</p>
                <pre>curl http://localhost:3000/api/health</pre>
            </div>

            <p><a href="/Index.html">📊 查看演示页面</a></p>
        </body>
        </html>
    `);
});

/**
 * GET /api/health - 健康检查
 */
app.get('/api/health', async (req, res) => {
    try {
        const inferenceServerAvailable = await checkInferenceServer();
        
        res.json({
            status: inferenceServerAvailable ? 'ok' : 'degraded',
            timestamp: new Date().toISOString(),
            services: {
                nodeServer: 'running',
                inferenceServer: inferenceServerAvailable ? 'running' : 'unavailable'
            },
            config: {
                inferenceServerUrl: CONFIG.inferenceServerUrl
            }
        });
    } catch (error) {
        res.status(500).json({
            status: 'error',
            message: error.message
        });
    }
});

/**
 * POST /api/predict - 预测单个文本
 * Body: { "text": "your text here" }
 */
app.post('/api/predict', async (req, res) => {
    try {
        const { text } = req.body;

        // 验证输入
        if (!text || typeof text !== 'string') {
            return res.status(400).json({
                error: 'Invalid input',
                message: 'Text must be a non-empty string'
            });
        }

        if (text.trim().length === 0) {
            return res.status(400).json({
                error: 'Invalid input',
                message: 'Text cannot be empty'
            });
        }

        // 调用推理服务进行预测
        console.log(`[预测] 文本: ${text.substring(0, 50)}...`);
        const result = await callInferencePredict(text);

        res.json({
            success: true,
            ...result
        });

    } catch (error) {
        console.error('预测错误:', error.message);
        res.status(503).json({
            error: 'Prediction failed',
            message: error.message
        });
    }
});

/**
 * POST /api/predict-batch - 批量预测
 * Body: { "texts": ["text1", "text2", ...] }
 */
app.post('/api/predict-batch', async (req, res) => {
    try {
        const { texts } = req.body;

        // 验证输入
        if (!Array.isArray(texts)) {
            return res.status(400).json({
                error: 'Invalid input',
                message: 'texts must be an array'
            });
        }

        if (texts.length === 0) {
            return res.status(400).json({
                error: 'Invalid input',
                message: 'texts array cannot be empty'
            });
        }

        if (texts.length > 100) {
            return res.status(400).json({
                error: 'Invalid input',
                message: 'Maximum 100 texts per request'
            });
        }

        // 验证每个文本
        for (let i = 0; i < texts.length; i++) {
            if (typeof texts[i] !== 'string' || texts[i].trim().length === 0) {
                return res.status(400).json({
                    error: 'Invalid input',
                    message: `Text at index ${i} is invalid`
                });
            }
        }

        // 调用推理服务进行批量预测
        console.log(`[批量预测] 文本数: ${texts.length}`);
        const result = await callInferencePredictBatch(texts);

        res.json({
            success: true,
            ...result
        });

    } catch (error) {
        console.error('批量预测错误:', error.message);
        res.status(503).json({
            error: 'Batch prediction failed',
            message: error.message
        });
    }
});

// 错误处理中间件
app.use((err, req, res, next) => {
    console.error('服务器错误:', err);
    res.status(500).json({
        error: 'Internal server error',
        message: err.message
    });
});

// ===== 启动服务器 =====
const PORT = process.env.PORT || 3000;

// 启动前检查推理服务
async function startServer() {
    console.log('='.repeat(80));
    console.log('🚀 Node.js 服务器启动');
    console.log('='.repeat(80));
    
    // 检查推理服务
    console.log(`\n🔍 检查推理服务: ${CONFIG.inferenceServerUrl}`);
    let inferenceServerAvailable = await checkInferenceServer();

    if (inferenceServerAvailable) {
        console.log('✅ 推理服务已连接');
    } else {
        console.warn('⚠️  推理服务暂不可用');

        if (CONFIG.autoStartInference) {
            console.log('⚙️ 配置为自动启动推理服务，正在尝试启动 Python 进程...');
            try {
                // 尝试启动并等待 /health
                // eslint-disable-next-line no-await-in-loop
                await startInferenceProcess();
                // 启动后再次检查
                inferenceServerAvailable = await checkInferenceServer();
                if (inferenceServerAvailable) console.log('✅ 推理服务已就绪');
            } catch (err) {
                console.error('自动启动推理服务失败:', err.message);
                console.warn('请手动启动 FastAPI 推理服务，例如: python Inference.py 或参考项目 README');
            }
        } else {
            console.warn('请确保 FastAPI 服务已启动 (AUTO_START_INFERENCE=false 时不会自动启动)');
        }
    }
    
    // 启动 Express 服务器
    app.listen(PORT, () => {
        console.log('\n' + '='.repeat(80));
        console.log('✅ 服务器启动成功');
        console.log('='.repeat(80));
        console.log(`📡 Node.js API 地址: http://localhost:${PORT}`);
        console.log(`🔗 推理服务地址: ${CONFIG.inferenceServerUrl}`);
        console.log(`📊 演示页面: http://localhost:${PORT}/Index.html`);
        console.log('='.repeat(80) + '\n');
    });
}

startServer().catch(err => {
    console.error('启动失败:', err);
    process.exit(1);
});

// 在主进程退出时确保子进程也被清理
process.on('exit', () => {
    stopInferenceProcess();
});
process.on('SIGINT', () => {
    stopInferenceProcess();
    process.exit(0);
});
process.on('SIGTERM', () => {
    stopInferenceProcess();
    process.exit(0);
});
process.on('uncaughtException', (err) => {
    console.error('未捕获异常，正在退出：', err);
    stopInferenceProcess();
    process.exit(1);
});