// The arithmetic of the visitor camera: picture sizes, sending rate, and automatic quality.
// Written without the newest language features, because phones can be old. Nothing here touches the page, so tests/test_guest_frontend.py can run it by itself.
globalThis.lumenGuestQuality = globalThis.lumenGuestQuality || (() => {
  const LEVELS = ["low", "medium", "high"];
  const PROFILES = {
    low: { long: 640, short: 360, fps: 8, jpeg: 0.55, requests: 2 },
    medium: { long: 960, short: 540, fps: 12, jpeg: 0.7, requests: 3 },
    high: { long: 1280, short: 720, fps: 15, jpeg: 0.78, requests: 3 },
  };

  // Keep the whole picture and its shape. A small camera picture is never enlarged, because that
  // would cost time without showing more.
  const fit = (width, height, level) => {
    const { long, short } = PROFILES[level];
    const scale = Math.min(1, long / Math.max(width, height), short / Math.min(width, height));
    const even = (value) => Math.max(32, Math.round((value * scale) / 2) * 2);
    return [even(width), even(height)];
  };

  // One clock for all pictures, however many requests are under way.
  class Pacer {
    constructor() {
      this._next = 0;
    }

    // Return 0 when a picture may be taken now, or the milliseconds to wait.
    wait(now, fps, underWay, requests) {
      if (underWay >= requests) return 10;
      if (now < this._next) return this._next - now;
      // Time that was missed is not made up with a burst.
      this._next = Math.max(this._next + 1000 / fps, now + 500 / fps);
      return 0;
    }
  }

  const POOR_DELAY = 450, GOOD_DELAY = 220;
  const POOR_NETWORK = 350, GOOD_NETWORK = 150;
  const DOWN_AFTER = 4000, UP_AFTER = 12000, SETTLE = 4000, LONGEST_UP = 120000;

  // Step down after a few bad seconds and up only after a long good time. If a step up fails, the
  // next one waits twice as long, so the picture does not keep switching.
  class AutoQuality {
    constructor(level = "medium", highest = "high") {
      this.level = level;
      this.delay = null;
      this.network = null;
      this._highest = LEVELS.indexOf(highest);
      this._answers = [];
      this._failures = [];
      this._badSince = this._goodSince = null;
      this._changed = this._raised = -Infinity;
      this._upAfter = UP_AFTER;
    }

    // A new result arrived after `delay` milliseconds.
    result(now, delay) {
      // The first seconds say little: the models and the browser are still warming up.
      if (this.delay === null) this._changed = now;
      this.delay = this.delay === null ? delay : this.delay * 0.8 + delay * 0.2;
      this._answers.push(now);
    }

    // Time on the way, without the time Lumen worked or waited.
    trip(time) {
      this.network = this.network === null ? time : this.network * 0.8 + time * 0.2;
    }

    failure(now) {
      this._failures.push(now);
    }

    // Results per second in the last three seconds.
    rate(now) {
      this._answers = this._answers.filter((time) => now - time <= 3000);
      return this._answers.length / 3;
    }

    _failing(now) {
      this._failures = this._failures.filter((time) => now - time <= 5000);
      return this._failures.length;
    }

    // Measured, so unknown until enough results arrived.
    connection(now) {
      if (this.network === null) return null;
      const failures = this._failing(now);
      if (failures > 2 || this.network > POOR_NETWORK) return "weak";
      return failures || this.network > GOOD_NETWORK ? "fair" : "good";
    }

    _move(now, step) {
      this.level = LEVELS[LEVELS.indexOf(this.level) + step];
      this._changed = now;
      this._badSince = this._goodSince = null;
      this._answers = [];
      return this.level;
    }

    // Call about once a second. Returns the new level after a change, otherwise null.
    decide(now) {
      if (this.delay === null || now - this._changed < SETTLE) return null;
      const wanted = PROFILES[this.level].fps, rate = this.rate(now), failures = this._failing(now);
      const bad = this.delay > POOR_DELAY || failures > 1 || rate < wanted * 0.55;
      const good = this.delay < GOOD_DELAY && !failures && rate > wanted * 0.8;
      this._badSince = bad ? this._badSince ?? now : null;
      this._goodSince = good ? this._goodSince ?? now : null;
      const index = LEVELS.indexOf(this.level);
      if (bad && index > 0 && now - this._badSince >= DOWN_AFTER) {
        this._upAfter = now - this._raised < 30000
          ? Math.min(LONGEST_UP, this._upAfter * 2) : this._upAfter;
        return this._move(now, -1);
      }
      if (good && index < this._highest && now - this._goodSince >= this._upAfter) {
        this._raised = now;
        return this._move(now, 1);
      }
      return null;
    }
  }

  // Where automatic quality starts. Browsers that do not describe the network start in the middle.
  const starting = (connection) => {
    if (connection?.saveData) return { level: "low", highest: "low" };
    if (/^(slow-2g|2g|3g)$/.test(connection?.effectiveType ?? "")) return { level: "low", highest: "high" };
    return { level: "medium", highest: "high" };
  };

  // Longer pauses after every failure in a row, a little uneven so that visitors do not all retry
  // at the same moment.
  const backoff = (failures, chance = Math.random()) =>
    Math.min(8000, 500 * 2 ** Math.max(0, failures - 1)) * (0.75 + chance / 2);

  return { LEVELS, PROFILES, fit, Pacer, AutoQuality, starting, backoff };
})();
