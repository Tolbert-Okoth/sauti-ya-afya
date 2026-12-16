/* server/server.js */
const express = require('express');
const cors = require('cors'); 
const { Pool } = require('pg');
const multer = require('multer');
const cloudinary = require('cloudinary').v2; 
const { rateLimit } = require('express-rate-limit');
const {
  MAX_SPOTS, parseSpots, requireAdminKey, cleanPromptEvents, cleanSavedPromptLog, MAX_PROMPT_LOG,
} = require('./lib/guards');
const { requireAccessKey } = require('./lib/access');
const rec = require('./lib/recordings');
require('dotenv').config();

const app = express();
// Render puts one proxy in front of the app; this lets the rate limit see the caller's address.
app.set('trust proxy', 1);

// ==========================================
// 1. CONFIGURATION
// ==========================================

cloudinary.config({ 
  cloud_name: process.env.CLOUDINARY_CLOUD_NAME, 
  api_key: process.env.CLOUDINARY_API_KEY, 
  api_secret: process.env.CLOUDINARY_API_SECRET,
  secure: true
});


// ==========================================
// 2. MIDDLEWARE (DYNAMIC CORS)
// ==========================================

const allowedOrigins = [
  "http://localhost:3000",
  "https://sautiyaafya.vercel.app"
];

const corsOptions = {
  origin: (origin, callback) => {
    if (!origin) return callback(null, true);
    if (allowedOrigins.indexOf(origin) !== -1 || origin.endsWith(".vercel.app")) {
      return callback(null, true);
    } else {
      console.log(`Blocked by CORS: ${origin}`);
      return callback(new Error('Not allowed by CORS'));
    }
  },
  credentials: true, 
  methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization', 'X-Requested-With', 'X-Access-Key']
};

app.use(cors(corsOptions));
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ limit: '50mb', extended: true }));

// ==========================================
// 3. DATABASE CONNECTION
// ==========================================
const dbConfig = process.env.DATABASE_URL 
  ? {
      connectionString: process.env.DATABASE_URL,
      ssl: { rejectUnauthorized: false } 
    }
  : {
      user: process.env.DB_USER || 'postgres',
      host: process.env.DB_HOST || 'localhost',
      database: process.env.DB_NAME || 'sautiyaafya',
      password: process.env.DB_PASSWORD || 'yourpassword',
      port: process.env.DB_PORT || 5432,
      ssl: false
    };

const db = new Pool(dbConfig);

// ==========================================
// 4. DATABASE SEEDING & RESET
// ==========================================
// These change or wipe the database (as do /api/users below), so they are shut unless ADMIN_KEY is set
// (16+ characters) and the request sends it in the X-Admin-Key header, for example:
//   curl -X POST -H "X-Admin-Key: $ADMIN_KEY" https://<server>/api/seed-counties

// 🛠️ SEED ROLES ROUTE (Run this to set up Admins/Doctors)
app.post('/api/seed-roles', requireAdminKey, async (req, res) => {
  try {
    console.log("⚠️ SEEDING USER ROLES...");

    const specialUsers = [
      { email: 'tolbert836@gmail.com', role: 'ADMIN', uid: 'admin_tolbert_uid' },
      { email: 'osumba30@gmail.com', role: 'DOCTOR', uid: 'doc_osumba_uid' }
    ];

    let count = 0;
    for (const user of specialUsers) {
      await db.query(`
        INSERT INTO users (email, role, firebase_uid)
        VALUES ($1, $2, $3)
        ON CONFLICT (email)
        DO UPDATE SET 
          role = EXCLUDED.role; 
      `, [user.email, user.role, user.uid]);
      count++;
    }

    console.log(`✅ Seeded ${count} special users.`);
    res.send(`✅ Database updated! Seeded ${count} users (Admin/Doctor).`);
  } catch (err) {
    console.error("❌ Seeding Failed:", err);
    res.status(500).send("Seeding Failed: " + err.message);
  }
});

// 🛠️ SEED COUNTIES ROUTE (Run this to fix the Dropdown!)
app.post('/api/seed-counties', requireAdminKey, async (req, res) => {
  const kenyaCounties = [
    { code: 1, name: "Mombasa" }, { code: 2, name: "Kwale" }, { code: 3, name: "Kilifi" },
    { code: 4, name: "Tana River" }, { code: 5, name: "Lamu" }, { code: 6, name: "Taita Taveta" },
    { code: 7, name: "Garissa" }, { code: 8, name: "Wajir" }, { code: 9, name: "Mandera" },
    { code: 10, name: "Marsabit" }, { code: 11, name: "Isiolo" }, { code: 12, name: "Meru" },
    { code: 13, name: "Tharaka-Nithi" }, { code: 14, name: "Embu" }, { code: 15, name: "Kitui" },
    { code: 16, name: "Machakos" }, { code: 17, name: "Makueni" }, { code: 18, name: "Nyandarua" },
    { code: 19, name: "Nyeri" }, { code: 20, name: "Kirinyaga" }, { code: 21, name: "Murang'a" },
    { code: 22, name: "Kiambu" }, { code: 23, name: "Turkana" }, { code: 24, name: "West Pokot" },
    { code: 25, name: "Samburu" }, { code: 26, name: "Trans Nzoia" }, { code: 27, name: "Uasin Gishu" },
    { code: 28, name: "Elgeyo Marakwet" }, { code: 29, name: "Nandi" }, { code: 30, name: "Baringo" },
    { code: 31, name: "Laikipia" }, { code: 32, name: "Nakuru" }, { code: 33, name: "Narok" },
    { code: 34, name: "Kajiado" }, { code: 35, name: "Kericho" }, { code: 36, name: "Bomet" },
    { code: 37, name: "Kakamega" }, { code: 38, name: "Vihiga" }, { code: 39, name: "Bungoma" },
    { code: 40, name: "Busia" }, { code: 41, name: "Siaya" }, { code: 42, name: "Kisumu" },
    { code: 43, name: "Homa Bay" }, { code: 44, name: "Migori" }, { code: 45, name: "Kisii" },
    { code: 46, name: "Nyamira" }, { code: 47, name: "Nairobi City" }
  ];

  try {
    console.log("⚠️ SEEDING COUNTIES...");
    // Clear bad data first (removes NULL codes)
    await db.query("DELETE FROM counties WHERE code IS NULL");
    
    for (const c of kenyaCounties) {
        await db.query(
            `INSERT INTO counties (code, name) VALUES ($1, $2) ON CONFLICT DO NOTHING`,
            [c.code, c.name]
        );
    }
    console.log("✅ Counties Seeded Successfully!");
    res.send(`✅ Success! Added ${kenyaCounties.length} counties to the database.`);
  } catch (err) {
    console.error("❌ Seeding Failed:", err);
    res.status(500).send("Seeding Failed: " + err.message);
  }
});

// 🛠️ HARD RESET ROUTE: drops every table, including all patient records.
app.post('/api/hard-reset', requireAdminKey, async (req, res) => {
  if (req.get('X-Confirm-Reset') !== 'drop-all-tables') {
    return res.status(400).send('Send the header X-Confirm-Reset: drop-all-tables to confirm.');
  }
  try {
    console.log("⚠️ STARTING HARD DATABASE RESET...");
    await db.query('DROP TABLE IF EXISTS user_settings CASCADE');
    await db.query('DROP TABLE IF EXISTS patients CASCADE');
    await db.query('DROP TABLE IF EXISTS users CASCADE');
    await db.query('DROP TABLE IF EXISTS counties CASCADE');
    
    // Recreate Tables
    await db.query(`
      CREATE TABLE users (
        id SERIAL PRIMARY KEY,
        firebase_uid VARCHAR(255) UNIQUE NOT NULL,
        email VARCHAR(255) UNIQUE NOT NULL,
        role VARCHAR(50) DEFAULT 'CHW',
        county_id INTEGER DEFAULT 47,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      );
    `);

    // ✅ UPDATED: Added 'dob' and changed 'age' to VARCHAR to handle "5y" strings
    await db.query(`
      CREATE TABLE patients (
        id SERIAL PRIMARY KEY,
        name VARCHAR(255),
        age VARCHAR(50), 
        dob DATE,
        location VARCHAR(255),
        phone VARCHAR(50),
        symptoms TEXT,
        diagnosis TEXT,
        risk_level VARCHAR(50),
        biomarkers JSONB,
        spectrogram TEXT,
        recording_url TEXT,
        county_id INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      );
    `);

    await db.query(`
      CREATE TABLE user_settings (
        user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
        language VARCHAR(10) DEFAULT 'en',
        offline_mode BOOLEAN DEFAULT false,
        auto_upload BOOLEAN DEFAULT true,
        notifications_enabled BOOLEAN DEFAULT true,
        confidence_threshold DECIMAL DEFAULT 0.75,
        export_moh BOOLEAN DEFAULT false,
        retain_logs BOOLEAN DEFAULT true,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (user_id)
      );
    `);

     await db.query(`
        CREATE TABLE counties (
            id SERIAL PRIMARY KEY,
            code INTEGER,
            name VARCHAR(255)
        );
     `);

    console.log("✅ Database Hard Reset Complete.");
    res.send("✅ Database successfully reset! You can now Log In.");
  } catch (err) {
    console.error("❌ Reset Failed:", err);
    res.status(500).send("Reset Failed: " + err.message);
  }
});


// ==========================================
// 5. MULTER & CLOUDINARY
// ==========================================
const storage = multer.memoryStorage();
const upload = multer({ storage, limits: { fileSize: 15 * 1024 * 1024, files: MAX_SPOTS + 1 } });


// ==========================================
// 6. ACCESS CODE (no logins)
// ==========================================
// Every route that reads, writes or deletes patient records needs a clinic access code in the X-Access-Key
// header (ACCESS_KEYS on Render; see lib/access.js). The app asks for it once per phone. Wrong codes are
// limited to 20 per 15 minutes from one address. The reset, seed and staff routes still use ADMIN_KEY (section 4).
const wrongCodeLimit = rateLimit({
  windowMs: 15 * 60 * 1000,
  limit: 20,
  standardHeaders: 'draft-8',
  legacyHeaders: false,
  skipSuccessfulRequests: true,
  requestWasSuccessful: (req, res) => res.statusCode !== 401,
  message: { message: 'Too many wrong access codes. Wait 15 minutes and try again.' },
});
const locked = [wrongCodeLimit, requireAccessKey];
const store = rec.cloudStore(cloudinary);

// ==========================================
// 7. ROUTES
// ==========================================

app.get('/', (req, res) => res.send("🛡️ SautiYaAfya Backend Online"));
app.get('/health', (req, res) => res.status(200).send('OK'));

// ✅ SMART LOGIN ROUTE
app.get('/api/counties', async (req, res) => {
    try {
        const result = await db.query('SELECT * FROM counties ORDER BY code ASC');
        res.json(result.rows);
    } catch (err) {
        res.status(500).send(err.message);
    }
});

app.get('/api/system-config', async (req, res) => {
    res.json({ confidence_threshold: 0.75 });
});

// The app checks a typed access code here before keeping it on the phone.
app.get('/api/check-access', locked, (req, res) => {
    res.json({ ok: true, saving_recordings: rec.savingEnabled(), retention_days: rec.retentionDays() });
});

// ✅ SAVE PATIENT (BULLETPROOF VERSION)
// This updated version handles upload failures gracefully so the app doesn't crash.
// Audio: up to four chest spots as `files` (with their places on the back as a JSON array in
// `recording_spots`), or one legacy `file`. Recordings are kept only when the caregiver agreed
// (`keep_recordings=yes`) and saving is on; each is stored privately (lib/recordings.js) and listed in
// biomarkers.recordings by file id, never by link. recording_url is no longer filled.
app.post('/api/patients', locked, upload.fields([{ name: 'file', maxCount: 1 }, { name: 'files', maxCount: MAX_SPOTS }]), async (req, res) => {
  // Recordings uploaded for a record that then fails to save are deleted again, so no file is left without a record.
  let uploaded = [];
  try {
    console.log("📝 Received Save Request");  // names are patient data: not logged

    const { 
        name, age, dob, location, phone, symptoms, 
        diagnosis, risk_level, biomarkers, spectrogram 
    } = req.body;
    
    // --- 1. SAFE AUDIO UPLOAD ---
    // If audio upload fails (timeout/network), we log it but continue saving the record.
    const recordingUrl = null;
    const spotFiles = req.files?.files || [];
    const legacyFile = req.files?.file?.[0];
    const incoming = spotFiles.length
        ? spotFiles.map((f, i) => ({
            spot: parseSpots(req.body.recording_spots, spotFiles.length)[i], file: f,
            input: rec.parseInputs(req.body.recording_inputs, spotFiles.length)[i],
          }))
        : legacyFile ? [{ spot: 1, file: legacyFile, input: 'unknown' }] : [];
    const keep = rec.consentGiven(req.body.keep_recordings) && rec.savingEnabled();
    let recordings = [];
    if (incoming.length && keep) {
        console.log(`🔹 Saving ${incoming.length} recordings privately...`);
        recordings = await Promise.all(incoming.map(async ({ spot, file, input }) => {
            const publicId = rec.newPublicId(rec.audioFormat(file).ext);
            try {
                await store.upload(file.buffer, publicId);
                return rec.recordingEntry(spot, file, publicId, new Date(), input);
            } catch (audioErr) {
                console.error(`⚠️ SPOT ${spot} AUDIO UPLOAD FAILED (Skipping):`, audioErr.message);
                return { spot, saved: false, failed: true };
            }
        }));
        uploaded = recordings.filter((r) => r.public_id);
    } else if (incoming.length) {
        console.log(`🔹 ${incoming.length} recordings not kept (${rec.savingEnabled() ? 'no caregiver agreement' : 'saving is off'}).`);
    }

    // --- 2. SAFE SPECTROGRAM HANDLING ---
    // Handles empty strings from "Verdict Only" mode without crashing.
    let finalSpectrogram = "";
    if (spectrogram && spectrogram.startsWith('data:image')) {
        try {
             console.log("🔹 Uploading Spectrogram...");
             const specResult = await cloudinary.uploader.upload(spectrogram, {
                 folder: 'sauti_spectrograms'
             });
             finalSpectrogram = specResult.secure_url;
        } catch (specErr) {
            console.error("⚠️ SPECTROGRAM UPLOAD FAILED (Skipping):", specErr.message);
        }
    } else {
        // Keep it empty/text if it's not a real image
        finalSpectrogram = spectrogram || "";
    }

    // --- 3. SAFE BIOMARKERS PARSING ---
    // Prevents "Invalid JSON" errors from crashing the database insert.
    let safeBiomarkers = {};
    try {
        if (typeof biomarkers === 'string') {
            safeBiomarkers = JSON.parse(biomarkers);
        } else {
            safeBiomarkers = biomarkers || {};
        }
    } catch (parseErr) {
        console.error("⚠️ JSON Parse Error (Using empty obj):", parseErr.message);
        safeBiomarkers = {}; 
    }
    // The app's own copy of biomarkers never decides what was stored: only the server's list counts.
    safeBiomarkers = { ...safeBiomarkers, recordings };
    // A prompt log sent with the first save is cleaned like a later append, so free text never gets in.
    if ('prompt_log' in safeBiomarkers) safeBiomarkers.prompt_log = cleanSavedPromptLog(safeBiomarkers.prompt_log);

    // --- 4. SAFE DATE HANDLING ---
    // Postgres throws error on empty string dates. Convert "" to NULL.
    const safeDob = dob === "" ? null : dob;

    // No sign-in, so no user to take a county from: the county name is kept in `location`.
    const county_id = 47;

    // --- 5. DATABASE INSERT ---
    const query = `
      INSERT INTO patients 
      (name, age, dob, location, phone, symptoms, diagnosis, risk_level, biomarkers, county_id, spectrogram, recording_url)
      VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
      RETURNING *;
    `;
    
    const newPatient = await db.query(query, [
        name, age, safeDob, location, phone, symptoms, diagnosis, 
        risk_level, safeBiomarkers, county_id, finalSpectrogram, recordingUrl
    ]);
    uploaded = [];
    
    console.log("✅ Patient Saved Successfully!");
    res.json(rec.publicRow(newPatient.rows[0]));

  } catch (err) {
    // 🛑 CRITICAL LOGGING: This will show up in Render Logs
    console.error("❌ CRITICAL SAVE ERROR:", err);
    console.error("❌ SQL State:", err.code); 
    for (const r of uploaded) {
        store.destroy({ public_id: r.public_id, resource_type: 'raw', type: 'authenticated' })
            .catch((e) => console.error('⚠️ Could not remove recording of unsaved record:', r.public_id, e.message));
    }
    res.status(500).json({ 
        message: "Failed to save patient record.",
        error: err.message 
    });
  }
});

// Health-worker prompt log: what the app showed and what the health worker did (shown / acted / dismissed).
// Appends to biomarkers.prompt_log of an existing record; only known prompt ids and fixed fields are stored.
app.post('/api/patients/:id/prompt-events', locked, async (req, res) => {
    const id = Number(req.params.id);
    const events = cleanPromptEvents(req.body);
    if (!Number.isInteger(id) || id < 1 || !events) return res.status(400).json({ message: 'Bad prompt events' });
    try {
        const result = await db.query(
            `UPDATE patients
                SET biomarkers = jsonb_set(COALESCE(biomarkers, '{}'::jsonb), '{prompt_log}',
                                           COALESCE(biomarkers->'prompt_log', '[]'::jsonb) || $1::jsonb)
              WHERE id = $2
                AND jsonb_array_length(COALESCE(biomarkers->'prompt_log', '[]'::jsonb)) + $3 <= $4
              RETURNING id`,
            [JSON.stringify(events), id, events.length, MAX_PROMPT_LOG]);
        if (!result.rows.length) return res.status(404).json({ message: 'Record not found or log full' });
        res.json({ saved: events.length });
    } catch (err) {
        res.status(500).json({ message: 'Error saving prompt events' });
    }
});

// Deleting a record deletes its recordings first. If a recording cannot be deleted, the record stays, so no
// recording is left behind without the record that explains it; the app shows the error and can try again.
app.delete('/api/patients/:id', locked, async (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id < 1) return res.status(400).json({ message: 'Bad record id' });
    try {
        const found = await db.query('SELECT id, biomarkers, recording_url FROM patients WHERE id = $1', [id]);
        if (!found.rows.length) return res.json({ message: "Case Resolved" });
        const assets = rec.assetsOf(found.rows[0]);
        if (assets.length && !rec.cloudinaryConfigured()) {
            return res.status(503).json({ message: 'The recordings cannot be deleted because Cloudinary is not set up.' });
        }
        for (const a of assets) await store.destroy(a);
        await db.query('DELETE FROM patients WHERE id = $1', [id]);
        res.json({ message: "Case Resolved" });
    } catch (err) {
        console.error('❌ Delete failed:', err.message);
        res.status(500).json({ message: "Error deleting case" });
    }
});

// Records as the clinic sees them: no recording links or file ids, only which spots can be played.
app.get('/api/patients', locked, async (req, res) => {
    try {
        const result = await db.query('SELECT * FROM patients ORDER BY created_at DESC');
        res.json(result.rows.map(rec.publicRow));
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// One saved recording, sent through the server so no link to the file ever reaches a phone.
app.get('/api/patients/:id/recordings/:spot', locked, async (req, res) => {
    const id = Number(req.params.id);
    const spot = Number(req.params.spot);
    if (!Number.isInteger(id) || id < 1 || !Number.isInteger(spot) || spot < 1 || spot > MAX_SPOTS) {
        return res.status(400).json({ message: 'Bad record or spot' });
    }
    try {
        const found = await db.query('SELECT id, biomarkers, recording_url FROM patients WHERE id = $1', [id]);
        const hit = found.rows.length ? rec.findRecording(found.rows[0], spot) : null;
        if (!hit) return res.status(404).json({ message: 'No saved recording for this spot' });
        const url = hit.kind === 'private' ? store.signedUrl(hit.entry.public_id) : hit.asset.url;
        const upstream = await fetch(url);
        if (!upstream.ok) return res.status(502).json({ message: 'The recording could not be fetched' });
        const body = Buffer.from(await upstream.arrayBuffer());
        res.set({
            'Content-Type': hit.kind === 'private' ? hit.entry.mime : hit.asset.mime,
            'Cache-Control': 'no-store',
            'Content-Length': String(body.length),
        });
        res.send(body);
    } catch (err) {
        console.error('❌ Recording fetch failed:', err.message);
        res.status(500).json({ message: 'Error fetching the recording' });
    }
});

app.get('/api/users', requireAdminKey, async (req, res) => {
  try {
    const result = await db.query('SELECT id, email, role, county_id, firebase_uid FROM users ORDER BY role');
    res.json(result.rows);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.delete('/api/users/:id', requireAdminKey, async (req, res) => {
  try {
    await db.query('DELETE FROM users WHERE id = $1', [req.params.id]);
    res.json({ message: "User deleted" });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/analytics', locked, async (req, res) => {
  try {
    const riskQuery = await db.query('SELECT risk_level, COUNT(*) FROM patients GROUP BY risk_level');
    const locQuery = await db.query('SELECT location, COUNT(*) FROM patients GROUP BY location');
    res.json({ risk: riskQuery.rows, location: locQuery.rows });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});


// ==========================================
// 8. RECORDING RETENTION
// ==========================================
// Once a day, private recordings older than RECORDING_RETENTION_DAYS (default 180) are deleted from Cloudinary
// and the record notes when. The rest of the record stays. Recordings saved before this change are not touched.
async function sweepRecordings() {
    if (!rec.cloudinaryConfigured()) return;
    const days = rec.retentionDays();
    try {
        const due = await db.query(
            `SELECT id, biomarkers FROM patients
              WHERE biomarkers->'recordings' @> $1::jsonb AND created_at < NOW() - make_interval(days => $2::int)`,
            [JSON.stringify([{ store: rec.STORE }]), days]);
        let removed = 0;
        for (const row of due.rows) {
            const { expired, recordings } = rec.expireRecordings(row.biomarkers, new Date(), days);
            if (!expired.length) continue;
            for (const publicId of expired) await store.destroy({ public_id: publicId, resource_type: 'raw', type: 'authenticated' });
            await db.query(
                `UPDATE patients SET biomarkers = jsonb_set(biomarkers, '{recordings}', $1::jsonb) WHERE id = $2`,
                [JSON.stringify(recordings), row.id]);
            removed += expired.length;
        }
        if (removed) console.log(`🧹 Deleted ${removed} recordings older than ${days} days.`);
    } catch (err) {
        console.error('⚠️ Recording sweep failed (will try again tomorrow):', err.message);
    }
}
// Tests load this file without starting the server or the sweep (server.test.js).
if (require.main === module) {
    setTimeout(sweepRecordings, 60 * 1000).unref();
    setInterval(sweepRecordings, 24 * 60 * 60 * 1000).unref();
    const PORT = process.env.PORT || 5000;
    app.listen(PORT, () => {
      console.log(`🚀 Orchestrator secured and running on port ${PORT}`);
    });
}

module.exports = { app, db, store, sweepRecordings };