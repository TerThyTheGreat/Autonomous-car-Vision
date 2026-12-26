/*
  arduino_camera_client.ino

  Arduino Uno R4 WiFi + caméra Arducam Mini 2MP Plus (B0067, capteur OV2640, interface SPI)
  -> serveur de vision (server_cv.py) qui tourne sur le PC.

  CE QUE FAIT CE PROGRAMME
  ------------------------
  1. Initialise la caméra (SPI pour les images, I2C pour régler le capteur).
  2. Boucle : capture une image JPEG, l'envoie au serveur (HTTP POST sur /frame),
     lit la décision renvoyée ("go", "slow" ou "stop") et la passe à applyDecision().

  POURQUOI SANS LA BIBLIOTHÈQUE ArduCAM ?
  ---------------------------------------
  La bibliothèque officielle ArduCAM ne définit ses types internes que pour certaines cartes
  (AVR, SAMD, ESP, STM32...) : sur l'Uno R4 (Renesas RA4M1) elle ne compile pas. Ce fichier pilote
  donc la caméra directement, en reproduisant la séquence de l'exemple officiel
  "ArduCAM_Mini_2MP_Plus_VideoStreaming". Les tables de registres du capteur viennent de la
  bibliothèque ArduCAM (licence MIT, rappelée plus bas) : il n'y a RIEN à installer ni à modifier.

  CÂBLAGE (module caméra -> Uno R4 WiFi)
  --------------------------------------
      CS   -> D7        (modifiable : CAM_CS_PIN)
      MOSI -> D11
      MISO -> D12
      SCK  -> D13
      GND  -> GND
      VCC  -> 5V
      SDA  -> A4  (SDA)
      SCL  -> A5  (SCL)
  Les broches du module sont dans cet ordre : CS, MOSI, MISO, SCK, GND, VCC, SDA, SCL.
  Ne pas utiliser LED_BUILTIN dans ce programme : sur l'Uno R4 elle est sur D13, donc sur SCK du SPI.

  MISE EN ROUTE
  -------------
  1. Arduino IDE : installer la carte "Arduino UNO R4 Boards" (Gestionnaire de cartes).
     La bibliothèque WiFiS3 est incluse avec la carte.
  2. Créer un dossier "arduino_camera_client" et y mettre CE fichier (le nom du dossier doit être
     identique au nom du fichier .ino), puis l'ouvrir dans l'IDE.
  3. Renseigner la section CONFIGURATION ci-dessous (Wi-Fi 2,4 GHz et adresse IP du PC).
  4. Choisir la carte "Arduino UNO R4 WiFi", téléverser, ouvrir le moniteur série à 115200 bauds.

  PAR ÉTAPES (recommandé)
  -----------------------
  Étape 1 : CAMERA_ONLY = true  -> teste uniquement la caméra (aucun Wi-Fi, aucun serveur).
            Le moniteur série doit afficher des images valides ("JPEG OK") avec leur taille.
  Étape 2 : CAMERA_ONLY = false -> envoie les images au serveur (server_cv.py lancé sur le PC).
            Regarder le résultat dans le navigateur : http://IP_DU_PC:8000/stream

  Messages d'erreur fréquents (moniteur série)
  --------------------------------------------
  "Erreur SPI"         : CS/MOSI/MISO/SCK mal branchés, ou module non alimenté.
  "Capteur non trouve" : SDA/SCL mal branchés (SPI OK mais le capteur ne répond pas en I2C).
  Image sombre/verte au début : normal, l'exposition automatique se règle (images d'échauffement).
  Image floue : tourner la bague de l'objectif pour faire la mise au point.
*/

#include <Wire.h>
#include <SPI.h>
#include <WiFiS3.h>

// ============================================================================
// CONFIGURATION
// ============================================================================

// --- Wi-Fi (uniquement 2,4 GHz ; le WPA2-Enterprise type eduroam n'est pas géré) ---
const char WIFI_SSID[] = "PC_MARIUS";
const char WIFI_PASS[] = "rdmfacile";

// --- Serveur de vision (server_cv.py) : adresse IP du PC (commande "ipconfig") ---
const char     SERVER_HOST[] = "192.168.112.35";
const uint16_t SERVER_PORT   = 8000;

// --- Mode test : true = caméra seule, sans Wi-Fi ni serveur ---
const bool CAMERA_ONLY = false;

// --- Caméra ---
enum Resolution { RES_160x120, RES_320x240, RES_352x288, RES_640x480 };
const Resolution CAM_RESOLUTION = RES_320x240;  // 320x240 correspond aux tests faits sur le PC
const uint8_t    CAM_CS_PIN     = 7;            // broche CS du module caméra
const uint8_t    JPEG_QS        = 0;            // 0 = réglage par défaut ; plus grand = image plus petite
                                                // mais plus compressée (essayer 20 à 50 pour accélérer l'envoi)
const uint8_t    WARMUP_FRAMES  = 5;            // images jetées au démarrage (exposition auto)

// --- Cadence : durée minimale entre deux images (0 = aussi vite que possible) ---
const uint32_t FRAME_PERIOD_MS = 0;

// --- Lecture SPI par blocs (plus rapide). Mettre 0 si la compilation échoue sur SPI.transfer(buf, n). ---
#ifndef USE_BULK_SPI
#define USE_BULK_SPI 0
#endif

// ============================================================================
// DÉCISION DU SERVEUR
// ============================================================================

enum Decision { DECISION_UNKNOWN, DECISION_GO, DECISION_SLOW, DECISION_STOP };

struct SensorReg { uint8_t reg; uint8_t val; };  // {0xFF,0xFF} marque la fin d'une table
enum FrameStatus { FRAME_OK, FRAME_NO_JPEG_START, FRAME_NO_JPEG_END, FRAME_NET_ERROR };

//TODO : branchez moteurs ici en fonction du résultat

void applyDecision(Decision d) {
  (void)d;
  // Exemple :
  //   if (d == DECISION_STOP || d == DECISION_UNKNOWN) { arreterMoteurs(); }
  //   else if (d == DECISION_SLOW)                     { avancerLentement(); }
  //   else                                             { avancer(); }
}

// ============================================================================
// REGISTRES DE LA PUCE ARDUCHIP (SPI) ET DU CAPTEUR OV2640 (I2C)
// ============================================================================

const uint8_t REG_TEST       = 0x00;  // registre de test SPI
const uint8_t REG_FIFO       = 0x04;  // contrôle du tampon d'image (FIFO)
const uint8_t FIFO_CLEAR     = 0x01;
const uint8_t FIFO_START     = 0x02;
const uint8_t REG_TRIG       = 0x41;  // état de la capture
const uint8_t CAP_DONE_MASK  = 0x08;
const uint8_t REG_FIFO_SIZE1 = 0x42;
const uint8_t REG_FIFO_SIZE2 = 0x43;
const uint8_t REG_FIFO_SIZE3 = 0x44;
const uint8_t BURST_FIFO_READ = 0x3C; // commande de lecture continue du tampon
const uint32_t MAX_FIFO_SIZE = 0x5FFFF; // taille du tampon : 384 Ko

const uint8_t OV2640_I2C_ADDR = 0x30;  // adresse I2C 7 bits du capteur

// Réglages
const uint32_t CAPTURE_TIMEOUT_MS  = 3000;
const uint32_t RESPONSE_TIMEOUT_MS = 5000;
const uint32_t WRITE_TIMEOUT_MS    = 5000;
const size_t   CHUNK_DATA          = 1024; // octets d'image envoyés par bloc


// SPI : 4 MHz, mode 0 (maximum conseillé par Arducam : 8 MHz)
static const SPISettings CAM_SPI(4000000, MSBFIRST, SPI_MODE0);

// Tampon d'envoi : [6 octets d'en-tête de bloc][données][CRLF][fin de transfert]
static uint8_t frameBuf[6 + CHUNK_DATA + 2 + 5 + 4];

static uint32_t frameCount = 0;

// ============================================================================
// TABLES DE REGISTRES DU CAPTEUR OV2640
// Extraites de la bibliothèque ArduCAM (ov2640_regs.h) - https://github.com/ArduCAM/Arduino
//
// The MIT License (MIT)
// Copyright (c) 2015 Lee
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software
// and associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// ============================================================================

static const SensorReg OV2640_JPEG_INIT[] = {
  {0xFF,0x00}, {0x2C,0xFF}, {0x2E,0xDF}, {0xFF,0x01}, {0x3C,0x32}, {0x11,0x00},
  {0x09,0x02}, {0x04,0x28}, {0x13,0xE5}, {0x14,0x48}, {0x2C,0x0C}, {0x33,0x78},
  {0x3A,0x33}, {0x3B,0xFB}, {0x3E,0x00}, {0x43,0x11}, {0x16,0x10}, {0x39,0x92},
  {0x35,0xDA}, {0x22,0x1A}, {0x37,0xC3}, {0x23,0x00}, {0x34,0xC0}, {0x36,0x1A},
  {0x06,0x88}, {0x07,0xC0}, {0x0D,0x87}, {0x0E,0x41}, {0x4C,0x00}, {0x48,0x00},
  {0x5B,0x00}, {0x42,0x03}, {0x4A,0x81}, {0x21,0x99}, {0x24,0x40}, {0x25,0x38},
  {0x26,0x82}, {0x5C,0x00}, {0x63,0x00}, {0x61,0x70}, {0x62,0x80}, {0x7C,0x05},
  {0x20,0x80}, {0x28,0x30}, {0x6C,0x00}, {0x6D,0x80}, {0x6E,0x00}, {0x70,0x02},
  {0x71,0x94}, {0x73,0xC1}, {0x12,0x40}, {0x17,0x11}, {0x18,0x43}, {0x19,0x00},
  {0x1A,0x4B}, {0x32,0x09}, {0x37,0xC0}, {0x4F,0x60}, {0x50,0xA8}, {0x6D,0x00},
  {0x3D,0x38}, {0x46,0x3F}, {0x4F,0x60}, {0x0C,0x3C}, {0xFF,0x00}, {0xE5,0x7F},
  {0xF9,0xC0}, {0x41,0x24}, {0xE0,0x14}, {0x76,0xFF}, {0x33,0xA0}, {0x42,0x20},
  {0x43,0x18}, {0x4C,0x00}, {0x87,0xD5}, {0x88,0x3F}, {0xD7,0x03}, {0xD9,0x10},
  {0xD3,0x82}, {0xC8,0x08}, {0xC9,0x80}, {0x7C,0x00}, {0x7D,0x00}, {0x7C,0x03},
  {0x7D,0x48}, {0x7D,0x48}, {0x7C,0x08}, {0x7D,0x20}, {0x7D,0x10}, {0x7D,0x0E},
  {0x90,0x00}, {0x91,0x0E}, {0x91,0x1A}, {0x91,0x31}, {0x91,0x5A}, {0x91,0x69},
  {0x91,0x75}, {0x91,0x7E}, {0x91,0x88}, {0x91,0x8F}, {0x91,0x96}, {0x91,0xA3},
  {0x91,0xAF}, {0x91,0xC4}, {0x91,0xD7}, {0x91,0xE8}, {0x91,0x20}, {0x92,0x00},
  {0x93,0x06}, {0x93,0xE3}, {0x93,0x05}, {0x93,0x05}, {0x93,0x00}, {0x93,0x04},
  {0x93,0x00}, {0x93,0x00}, {0x93,0x00}, {0x93,0x00}, {0x93,0x00}, {0x93,0x00},
  {0x93,0x00}, {0x96,0x00}, {0x97,0x08}, {0x97,0x19}, {0x97,0x02}, {0x97,0x0C},
  {0x97,0x24}, {0x97,0x30}, {0x97,0x28}, {0x97,0x26}, {0x97,0x02}, {0x97,0x98},
  {0x97,0x80}, {0x97,0x00}, {0x97,0x00}, {0xC3,0xED}, {0xA4,0x00}, {0xA8,0x00},
  {0xC5,0x11}, {0xC6,0x51}, {0xBF,0x80}, {0xC7,0x10}, {0xB6,0x66}, {0xB8,0xA5},
  {0xB7,0x64}, {0xB9,0x7C}, {0xB3,0xAF}, {0xB4,0x97}, {0xB5,0xFF}, {0xB0,0xC5},
  {0xB1,0x94}, {0xB2,0x0F}, {0xC4,0x5C}, {0xC0,0x64}, {0xC1,0x4B}, {0x8C,0x00},
  {0x86,0x3D}, {0x50,0x00}, {0x51,0xC8}, {0x52,0x96}, {0x53,0x00}, {0x54,0x00},
  {0x55,0x00}, {0x5A,0xC8}, {0x5B,0x96}, {0x5C,0x00}, {0xD3,0x00}, {0xC3,0xED},
  {0x7F,0x00}, {0xDA,0x00}, {0xE5,0x1F}, {0xE1,0x67}, {0xE0,0x00}, {0xDD,0x7F},
  {0x05,0x00}, {0x12,0x40}, {0xD3,0x04}, {0xC0,0x16}, {0xC1,0x12}, {0x8C,0x00},
  {0x86,0x3D}, {0x50,0x00}, {0x51,0x2C}, {0x52,0x24}, {0x53,0x00}, {0x54,0x00},
  {0x55,0x00}, {0x5A,0x2C}, {0x5B,0x24}, {0x5C,0x00}, {0xFF,0xFF}
};

static const SensorReg OV2640_YUV422[] = {
  {0xFF,0x00}, {0x05,0x00}, {0xDA,0x10}, {0xD7,0x03}, {0xDF,0x00}, {0x33,0x80},
  {0x3C,0x40}, {0xE1,0x77}, {0x00,0x00}, {0xFF,0xFF}
};

static const SensorReg OV2640_JPEG[] = {
  {0xE0,0x14}, {0xE1,0x77}, {0xE5,0x1F}, {0xD7,0x03}, {0xDA,0x10}, {0xE0,0x00},
  {0xFF,0x01}, {0x04,0x08}, {0xFF,0xFF}
};

static const SensorReg OV2640_160x120_JPEG[] = {
  {0xFF,0x01}, {0x12,0x40}, {0x17,0x11}, {0x18,0x43}, {0x19,0x00}, {0x1A,0x4B},
  {0x32,0x09}, {0x4F,0xCA}, {0x50,0xA8}, {0x5A,0x23}, {0x6D,0x00}, {0x39,0x12},
  {0x35,0xDA}, {0x22,0x1A}, {0x37,0xC3}, {0x23,0x00}, {0x34,0xC0}, {0x36,0x1A},
  {0x06,0x88}, {0x07,0xC0}, {0x0D,0x87}, {0x0E,0x41}, {0x4C,0x00}, {0xFF,0x00},
  {0xE0,0x04}, {0xC0,0x64}, {0xC1,0x4B}, {0x86,0x35}, {0x50,0x92}, {0x51,0xC8},
  {0x52,0x96}, {0x53,0x00}, {0x54,0x00}, {0x55,0x00}, {0x57,0x00}, {0x5A,0x28},
  {0x5B,0x1E}, {0x5C,0x00}, {0xE0,0x00}, {0xFF,0xFF}
};

static const SensorReg OV2640_320x240_JPEG[] = {
  {0xFF,0x01}, {0x12,0x40}, {0x17,0x11}, {0x18,0x43}, {0x19,0x00}, {0x1A,0x4B},
  {0x32,0x09}, {0x4F,0xCA}, {0x50,0xA8}, {0x5A,0x23}, {0x6D,0x00}, {0x39,0x12},
  {0x35,0xDA}, {0x22,0x1A}, {0x37,0xC3}, {0x23,0x00}, {0x34,0xC0}, {0x36,0x1A},
  {0x06,0x88}, {0x07,0xC0}, {0x0D,0x87}, {0x0E,0x41}, {0x4C,0x00}, {0xFF,0x00},
  {0xE0,0x04}, {0xC0,0x64}, {0xC1,0x4B}, {0x86,0x35}, {0x50,0x89}, {0x51,0xC8},
  {0x52,0x96}, {0x53,0x00}, {0x54,0x00}, {0x55,0x00}, {0x57,0x00}, {0x5A,0x50},
  {0x5B,0x3C}, {0x5C,0x00}, {0xE0,0x00}, {0xFF,0xFF}
};

static const SensorReg OV2640_352x288_JPEG[] = {
  {0xFF,0x01}, {0x12,0x40}, {0x17,0x11}, {0x18,0x43}, {0x19,0x00}, {0x1A,0x4B},
  {0x32,0x09}, {0x4F,0xCA}, {0x50,0xA8}, {0x5A,0x23}, {0x6D,0x00}, {0x39,0x12},
  {0x35,0xDA}, {0x22,0x1A}, {0x37,0xC3}, {0x23,0x00}, {0x34,0xC0}, {0x36,0x1A},
  {0x06,0x88}, {0x07,0xC0}, {0x0D,0x87}, {0x0E,0x41}, {0x4C,0x00}, {0xFF,0x00},
  {0xE0,0x04}, {0xC0,0x64}, {0xC1,0x4B}, {0x86,0x35}, {0x50,0x89}, {0x51,0xC8},
  {0x52,0x96}, {0x53,0x00}, {0x54,0x00}, {0x55,0x00}, {0x57,0x00}, {0x5A,0x58},
  {0x5B,0x48}, {0x5C,0x00}, {0xE0,0x00}, {0xFF,0xFF}
};

static const SensorReg OV2640_640x480_JPEG[] = {
  {0xFF,0x01}, {0x11,0x01}, {0x12,0x00}, {0x17,0x11}, {0x18,0x75}, {0x32,0x36},
  {0x19,0x01}, {0x1A,0x97}, {0x03,0x0F}, {0x37,0x40}, {0x4F,0xBB}, {0x50,0x9C},
  {0x5A,0x57}, {0x6D,0x80}, {0x3D,0x34}, {0x39,0x02}, {0x35,0x88}, {0x22,0x0A},
  {0x37,0x40}, {0x34,0xA0}, {0x06,0x02}, {0x0D,0xB7}, {0x0E,0x01}, {0xFF,0x00},
  {0xE0,0x04}, {0xC0,0xC8}, {0xC1,0x96}, {0x86,0x3D}, {0x50,0x89}, {0x51,0x90},
  {0x52,0x2C}, {0x53,0x00}, {0x54,0x00}, {0x55,0x88}, {0x57,0x00}, {0x5A,0xA0},
  {0x5B,0x78}, {0x5C,0x00}, {0xD3,0x04}, {0xE0,0x00}, {0xFF,0xFF}
};

// ============================================================================
// OUTILS D'AFFICHAGE
// ============================================================================

static void logLine(const char *msg) {
  Serial.println(msg);
}

static void logFmt(const char *fmt, unsigned long a = 0, unsigned long b = 0, unsigned long c = 0, unsigned long d = 0) {
  char line[160];
  snprintf(line, sizeof(line), fmt, a, b, c, d);
  Serial.println(line);
}

// ============================================================================
// BAS NIVEAU : SPI (puce ArduChip) ET I2C (capteur)
// ============================================================================

static void spiWriteReg(uint8_t addr, uint8_t value) {
  SPI.beginTransaction(CAM_SPI);
  digitalWrite(CAM_CS_PIN, LOW);
  SPI.transfer((uint8_t)(addr | 0x80));   // bit 7 = écriture
  SPI.transfer(value);
  digitalWrite(CAM_CS_PIN, HIGH);
  SPI.endTransaction();
}

static uint8_t spiReadReg(uint8_t addr) {
  SPI.beginTransaction(CAM_SPI);
  digitalWrite(CAM_CS_PIN, LOW);
  SPI.transfer((uint8_t)(addr & 0x7F));   // bit 7 = 0 : lecture
  uint8_t value = SPI.transfer(0x00);
  digitalWrite(CAM_CS_PIN, HIGH);
  SPI.endTransaction();
  return value;
}

// Lit n octets du tampon (la transaction SPI doit être ouverte, CS à l'état bas).
static void spiReadBlock(uint8_t *dst, size_t n) {
#if USE_BULK_SPI
  memset(dst, 0, n);
  SPI.transfer(dst, n);
#else
  for (size_t i = 0; i < n; i++) dst[i] = SPI.transfer(0x00);
#endif
}

static bool sensorWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(OV2640_I2C_ADDR);
  Wire.write(reg);
  Wire.write(value);
  bool ok = (Wire.endTransmission() == 0);
  delay(1);
  return ok;
}

static bool sensorRead(uint8_t reg, uint8_t &value) {
  Wire.beginTransmission(OV2640_I2C_ADDR);
  Wire.write(reg);
  Wire.endTransmission();
  Wire.requestFrom((uint8_t)OV2640_I2C_ADDR, (size_t)1);
  bool ok = Wire.available() > 0;
  if (ok) value = (uint8_t)Wire.read();
  delay(1);
  return ok;
}

// Écrit une table de registres ; retourne le nombre d'échecs I2C.
static uint16_t sensorWriteTable(const SensorReg *t) {
  uint16_t errors = 0;
  while (!(t->reg == 0xFF && t->val == 0xFF)) {
    if (!sensorWrite(t->reg, t->val)) errors++;
    t++;
  }
  return errors;
}

// ============================================================================
// CAMÉRA : INITIALISATION ET CAPTURE
// ============================================================================

static void fifoClear()   { spiWriteReg(REG_FIFO, FIFO_CLEAR); }
static void fifoStart()   { spiWriteReg(REG_FIFO, FIFO_START); }

static uint32_t fifoLength() {
  uint32_t len1 = spiReadReg(REG_FIFO_SIZE1);
  uint32_t len2 = spiReadReg(REG_FIFO_SIZE2);
  uint32_t len3 = spiReadReg(REG_FIFO_SIZE3) & 0x7F;
  return ((len3 << 16) | (len2 << 8) | len1) & 0x7FFFFF;
}

// Lance une capture et attend la fin. Retourne false en cas de dépassement du délai.
static bool captureToFifo() {
  fifoClear();
  fifoClear();
  fifoStart();
  uint32_t t0 = millis();
  while (!(spiReadReg(REG_TRIG) & CAP_DONE_MASK)) {
    if (millis() - t0 > CAPTURE_TIMEOUT_MS) return false;
  }
  return true;
}

static void setResolution(Resolution r) {
  const SensorReg *table = OV2640_320x240_JPEG;
  switch (r) {
    case RES_160x120: table = OV2640_160x120_JPEG; break;
    case RES_320x240: table = OV2640_320x240_JPEG; break;
    case RES_352x288: table = OV2640_352x288_JPEG; break;
    case RES_640x480: table = OV2640_640x480_JPEG; break;
  }
  sensorWriteTable(table);
}

// Initialise la caméra. Ne retourne que lorsque tout fonctionne (réessaie en boucle sinon).
static void initCamera() {
  // Réinitialisation de la puce ArduChip
  spiWriteReg(0x07, 0x80);
  delay(100);
  spiWriteReg(0x07, 0x00);
  delay(100);

  // 1) Test du bus SPI : on écrit 0x55 dans un registre et on le relit
  while (true) {
    spiWriteReg(REG_TEST, 0x55);
    uint8_t value = spiReadReg(REG_TEST);
    if (value == 0x55) {
      logLine("SPI OK");
      break;
    }
    logFmt("Erreur SPI (lu 0x%02lX au lieu de 0x55) : verifier CS(D7) MOSI(D11) MISO(D12) SCK(D13) et l'alimentation", value);
    delay(1000);
  }

  // 2) Détection du capteur OV2640 par son identifiant (I2C)
  while (true) {
    uint8_t vid = 0, pid = 0;
    sensorWrite(0xFF, 0x01);
    bool okRead = sensorRead(0x0A, vid) && sensorRead(0x0B, pid);
    if (okRead && vid == 0x26 && (pid == 0x41 || pid == 0x42)) {
      logLine("Capteur OV2640 detecte");
      break;
    }
    logFmt("Capteur non trouve (id lu 0x%02lX 0x%02lX) : verifier SDA(A4) et SCL(A5)", vid, pid);
    delay(1000);
  }

  // 3) Configuration du capteur en mode JPEG (séquence de l'exemple officiel)
  uint16_t errors = 0;
  sensorWrite(0xFF, 0x01);
  sensorWrite(0x12, 0x80);   // reset du capteur
  delay(100);
  errors += sensorWriteTable(OV2640_JPEG_INIT);
  errors += sensorWriteTable(OV2640_YUV422);
  errors += sensorWriteTable(OV2640_JPEG);
  sensorWrite(0xFF, 0x01);
  sensorWrite(0x15, 0x00);
  setResolution(CAM_RESOLUTION);
  if (JPEG_QS > 0) {
    sensorWrite(0xFF, 0x00);
    sensorWrite(0x44, JPEG_QS);   // facteur de quantification JPEG
  }
  if (errors > 0) {
    logFmt("Attention : %lu ecritures I2C ont echoue pendant la configuration", errors);
  }
  delay(1000);
  fifoClear();

  // 4) Images d'échauffement : laissent l'exposition et la balance des blancs se régler
  for (uint8_t i = 0; i < WARMUP_FRAMES; i++) {
    captureToFifo();
    fifoClear();
    delay(50);
  }
  logLine("Camera prete");
}

// ============================================================================
// RÉSEAU
// ============================================================================

static void connectWifi() {
  if (WiFi.status() == WL_NO_MODULE) {
    logLine("Module Wi-Fi introuvable : carte non compatible ?");
    while (true) delay(1000);
  }
  String fv = WiFi.firmwareVersion();
  if (fv < WIFI_FIRMWARE_LATEST_VERSION) {
    logLine("Conseil : mettre a jour le micrologiciel du module Wi-Fi (outil de mise a jour de l'IDE)");
  }
  unsigned long attempt = 0;
  while (WiFi.status() != WL_CONNECTED) {
    attempt++;
    logFmt("Connexion au Wi-Fi (essai %lu)...", attempt);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(250);
  }
  IPAddress ip = WiFi.localIP();
  logFmt("Wi-Fi connecte, IP de la carte : %lu.%lu.%lu.%lu",
         (unsigned long)ip[0], (unsigned long)ip[1], (unsigned long)ip[2], (unsigned long)ip[3]);
  char url[80];
  snprintf(url, sizeof(url), "Flux annote dans le navigateur : http://%s:%u/stream", SERVER_HOST, (unsigned)SERVER_PORT);
  logLine(url);
}

// Envoie tout le tampon, en gérant les écritures partielles.
static bool writeAll(WiFiClient &client, const uint8_t *data, size_t len) {
  size_t offset = 0;
  uint32_t lastProgress = millis();
  while (offset < len) {
    size_t written = client.write(data + offset, len - offset);
    if (written > 0) {
      offset += written;
      lastProgress = millis();
    } else {
      if (!client.connected() || millis() - lastProgress > WRITE_TIMEOUT_MS) return false;
      delay(1);
    }
  }
  return true;
}

static bool sendHeaders(WiFiClient &client) {
  char header[220];
  int n = snprintf(header, sizeof(header),
                   "POST /frame?format=text HTTP/1.1\r\n"
                   "Host: %s:%u\r\n"
                   "Content-Type: image/jpeg\r\n"
                   "Transfer-Encoding: chunked\r\n"
                   "Connection: close\r\n"
                   "\r\n",
                   SERVER_HOST, (unsigned)SERVER_PORT);
  if (n <= 0 || (size_t)n >= sizeof(header)) return false;
  return writeAll(client, (const uint8_t *)header, (size_t)n);
}

// Lit la réponse du serveur "au fil de l'eau" (sans stocker les en-têtes, dont la taille est
// imprévisible) et en tire la décision. S'arrête dès que la décision est connue ou que le serveur
// répond par une erreur, sans attendre la fermeture de la connexion.
static Decision readDecision(WiFiClient &client, int &httpStatus) {
  char statusLine[40];
  size_t statusLen = 0;
  bool haveStatus = false;
  uint8_t endState = 0;        // avancement de la détection de la fin des en-têtes ("\r\n\r\n")
  bool inBody = false;
  char body[8];
  size_t bodyLen = 0;
  httpStatus = 0;
  statusLine[0] = '\0';
  body[0] = '\0';

  uint32_t t0 = millis();
  while (millis() - t0 < RESPONSE_TIMEOUT_MS) {
    while (client.available()) {
      int c = client.read();
      if (c < 0) break;

      if (!inBody) {
        if (!haveStatus) {                                    // première ligne : "HTTP/1.0 200 OK"
          if (c == '\n') {
            statusLine[statusLen] = '\0';
            if (sscanf(statusLine, "HTTP/%*d.%*d %d", &httpStatus) != 1) httpStatus = 0;
            haveStatus = true;
          } else if (c != '\r' && statusLen < sizeof(statusLine) - 1) {
            statusLine[statusLen++] = (char)c;
          }
        }
        switch (endState) {                                   // détecte la ligne vide qui termine les en-têtes
          case 0: endState = (c == '\r') ? 1 : 0; break;
          case 1: endState = (c == '\n') ? 2 : ((c == '\r') ? 1 : 0); break;
          case 2: endState = (c == '\r') ? 3 : 0; break;
          default: endState = (c == '\n') ? 4 : ((c == '\r') ? 1 : 0); break;
        }
        if (endState == 4) {
          inBody = true;
          if (httpStatus != 200) return DECISION_UNKNOWN;     // erreur du serveur : inutile d'attendre
        }
      } else if (bodyLen < sizeof(body) - 1) {
        body[bodyLen++] = (char)c;
        body[bodyLen] = '\0';
        if (bodyLen >= 4 && strncmp(body, "stop", 4) == 0) return DECISION_STOP;
        if (bodyLen >= 4 && strncmp(body, "slow", 4) == 0) return DECISION_SLOW;
        if (bodyLen >= 2 && strncmp(body, "go", 2) == 0)   return DECISION_GO;
      }
    }
    if (!client.connected() && !client.available()) break;    // le serveur a fermé la connexion
    delay(2);
  }
  return DECISION_UNKNOWN;
}

// ============================================================================
// LECTURE DU TAMPON ET ENVOI EN BLOCS ("chunked")
// ============================================================================


// Lit le tampon de la caméra, isole le JPEG (de FF D8 à FF D9) et, si client != NULL,
// l'envoie au serveur au fil de la lecture. Le nombre d'octets JPEG est rendu dans jpegBytes.
static FrameStatus streamFifo(WiFiClient *client, uint32_t fifoLen, uint32_t &jpegBytes) {
  static const char HEX_DIGITS[] = "0123456789ABCDEF";
  uint8_t *data = frameBuf + 6;           // les 6 octets d'avant sont réservés à l'en-tête de bloc
  FrameStatus status = FRAME_OK;
  bool started = false, ended = false;
  uint8_t prev = 0;
  uint32_t remaining = fifoLen;
  jpegBytes = 0;

  SPI.beginTransaction(CAM_SPI);
  digitalWrite(CAM_CS_PIN, LOW);
  SPI.transfer(BURST_FIFO_READ);          // début de la lecture continue

  while (!ended && remaining > 0) {
    size_t n = remaining < CHUNK_DATA ? (size_t)remaining : CHUNK_DATA;
    spiReadBlock(data, n);
    remaining -= n;

    size_t from = 0, to = n;              // partie de ce bloc qui appartient au JPEG : [from, to)
    size_t scan = 0;                      // premier octet à examiner pour trouver la fin
    if (!started) {
      bool found = false;
      for (size_t i = 0; i < n; i++) {
        uint8_t b = data[i];
        if (prev == 0xFF && b == 0xD8 && i > 0) {
          from = i - 1;                   // le JPEG commence à l'octet FF qui précède D8
          scan = i + 1;
          found = true;
          break;
        }
        prev = b;
      }
      if (!found) continue;               // pas encore d'en-tête JPEG : on lit la suite
      started = true;
      prev = 0xD8;
    }

    for (size_t i = scan; i < n; i++) {   // recherche de la fin du JPEG (FF D9)
      uint8_t b = data[i];
      if (prev == 0xFF && b == 0xD9) {
        to = i + 1;
        ended = true;
        break;
      }
      prev = b;
    }

    size_t m = to - from;
    jpegBytes += (uint32_t)m;

    if (client != NULL) {
      // Bloc "chunked" : taille en hexadécimal sur 4 chiffres + CRLF, données, CRLF
      uint8_t *start = frameBuf + from;   // = data + from - 6
      start[0] = HEX_DIGITS[(m >> 12) & 0xF];
      start[1] = HEX_DIGITS[(m >> 8) & 0xF];
      start[2] = HEX_DIGITS[(m >> 4) & 0xF];
      start[3] = HEX_DIGITS[m & 0xF];
      start[4] = '\r';
      start[5] = '\n';
      uint8_t *tail = data + to;
      *tail++ = '\r';
      *tail++ = '\n';
      if (ended) {                        // bloc final de taille 0
        *tail++ = '0';
        *tail++ = '\r';
        *tail++ = '\n';
        *tail++ = '\r';
        *tail++ = '\n';
      }
      if (!writeAll(*client, start, (size_t)(tail - start))) {
        status = FRAME_NET_ERROR;
        break;
      }
    }
  }

  digitalWrite(CAM_CS_PIN, HIGH);
  SPI.endTransaction();

  if (status == FRAME_OK && !ended) {
    status = started ? FRAME_NO_JPEG_END : FRAME_NO_JPEG_START;
    // Referme proprement la requête pour que le serveur réponde (erreur 400) au lieu d'attendre
    if (client != NULL) writeAll(*client, (const uint8_t *)"0\r\n\r\n", 5);
  }
  return status;
}

// ============================================================================
// PROGRAMME PRINCIPAL
// ============================================================================

void setup() {
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) { }   // attend le moniteur série (3 s au maximum)

  logLine("");
  logLine("=== Camera Arducam 2MP Plus + Uno R4 WiFi ===");
  logLine(CAMERA_ONLY ? "Mode : camera seule (CAMERA_ONLY = true)" : "Mode : envoi au serveur de vision");

  pinMode(CAM_CS_PIN, OUTPUT);
  digitalWrite(CAM_CS_PIN, HIGH);
  Wire.begin();
  Wire.setClock(100000);
  SPI.begin();

  initCamera();
  if (!CAMERA_ONLY) connectWifi();
}

void loop() {
  uint32_t tStart = millis();
  frameCount++;

  // 1) Capture dans le tampon de la caméra
  if (!captureToFifo()) {
    logLine("Capture impossible : delai depasse (camera bloquee ?)");
    fifoClear();
    delay(500);
    return;
  }
  uint32_t tCaptured = millis();
  uint32_t fifoLen = fifoLength();
  if (fifoLen == 0 || fifoLen >= MAX_FIFO_SIZE) {
    logFmt("Taille de tampon invalide : %lu octets", fifoLen);
    fifoClear();
    delay(200);
    return;
  }

  uint32_t jpegBytes = 0;
  Decision decision = DECISION_UNKNOWN;
  int httpStatus = 0;
  FrameStatus status;

  if (CAMERA_ONLY) {
    // 2a) Test caméra : on lit et on vérifie le JPEG, sans l'envoyer
    status = streamFifo(NULL, fifoLen, jpegBytes);
  } else {
    // 2b) Envoi au serveur
    if (WiFi.status() != WL_CONNECTED) connectWifi();
    WiFiClient client;
    if (!client.connect(SERVER_HOST, SERVER_PORT)) {
      logLine("Connexion au serveur impossible : verifier l'IP du PC, le serveur et le pare-feu");
      fifoClear();
      applyDecision(DECISION_UNKNOWN);
      delay(1000);
      return;
    }
    if (sendHeaders(client)) {
      status = streamFifo(&client, fifoLen, jpegBytes);
      if (status != FRAME_NET_ERROR) decision = readDecision(client, httpStatus);
    } else {
      status = FRAME_NET_ERROR;
    }
    client.stop();
  }
  fifoClear();

  // 3) Action et compte rendu
  applyDecision(decision);
  uint32_t tEnd = millis();

  const char *decisionText = "inconnue";
  if (decision == DECISION_GO) decisionText = "go";
  else if (decision == DECISION_SLOW) decisionText = "slow";
  else if (decision == DECISION_STOP) decisionText = "stop";

  char line[200];
  if (status == FRAME_OK) {
    if (CAMERA_ONLY) {
      snprintf(line, sizeof(line), "[%lu] JPEG OK : %lu octets | capture %lu ms | lecture %lu ms",
               (unsigned long)frameCount, (unsigned long)jpegBytes,
               (unsigned long)(tCaptured - tStart), (unsigned long)(tEnd - tCaptured));
    } else {
      snprintf(line, sizeof(line), "[%lu] decision : %s (HTTP %d) | %lu octets | capture %lu ms | envoi %lu ms | total %lu ms",
               (unsigned long)frameCount, decisionText, httpStatus, (unsigned long)jpegBytes,
               (unsigned long)(tCaptured - tStart), (unsigned long)(tEnd - tCaptured), (unsigned long)(tEnd - tStart));
    }
  } else if (status == FRAME_NET_ERROR) {
    snprintf(line, sizeof(line), "[%lu] Erreur reseau pendant l'envoi", (unsigned long)frameCount);
  } else if (status == FRAME_NO_JPEG_START) {
    snprintf(line, sizeof(line), "[%lu] Pas d'en-tete JPEG (FF D8) dans %lu octets lus : probleme de lecture SPI",
             (unsigned long)frameCount, (unsigned long)fifoLen);
  } else {
    snprintf(line, sizeof(line), "[%lu] JPEG incomplet (pas de FF D9)", (unsigned long)frameCount);
  }
  logLine(line);

  // 4) Cadence
  uint32_t period = CAMERA_ONLY && FRAME_PERIOD_MS < 500 ? 500 : FRAME_PERIOD_MS;
  uint32_t elapsed = millis() - tStart;
  if (elapsed < period) delay(period - elapsed);
}