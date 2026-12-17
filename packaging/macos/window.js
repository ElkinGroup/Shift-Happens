// The window of "Install Shift Happens.app" and "Uninstall Shift Happens.app": runs install.sh hidden and shows its
// progress, one step at a time. Started by the app's executable (a shell script) as
//
//   /usr/bin/osascript -l JavaScript window.js install|uninstall INSTALL_SH PROGRESS_FILE
//
// JavaScript for Automation with its bridge to AppKit, because every Mac has osascript, signed by Apple, for both
// chips: the kit needs no compiled code of its own, so nothing in it needs a signature. install.sh --progress adds one
// JSON line per event to PROGRESS_FILE; this window reads the file
// twice a second and works out MB/s and the time left from the bytes received. Cancel creates PROGRESS_FILE.cancel, on
// which install.sh stops what it started and removes a first installation (a TERM after 15 s if it has not ended).
// After a failure: its sentence, Copy details (the sentence, the Mac's version and the end of install.log, onto the
// clipboard), Try again and Close. After an install, it opens the app and closes.
ObjC.import('Cocoa');

function run(argv) {
  const mode = argv[0], script = argv[1], progressFile = argv[2];
  const installing = mode === 'install';
  const app = $.NSApplication.sharedApplication;
  app.setActivationPolicy(0);                                   // a regular app: in the Dock, can take the keyboard

  const window = $.NSWindow.alloc.initWithContentRectStyleMaskBackingDefer(
    $.NSMakeRect(0, 0, 520, 210), 1 | 4, 2, false);             // titled, minimizable; buffered
  window.setTitle(installing ? 'Install Shift Happens' : 'Uninstall Shift Happens');
  const view = window.contentView;

  function label(y, height, size, bold) {
    const field = $.NSTextField.wrappingLabelWithString('');
    field.setFrame($.NSMakeRect(24, y, 472, height));
    field.setFont(bold ? $.NSFont.boldSystemFontOfSize(size) : $.NSFont.systemFontOfSize(size));
    view.addSubview(field);
    return field;
  }
  const headline = label(166, 22, 15, true);
  const bar = $.NSProgressIndicator.alloc.initWithFrame($.NSMakeRect(24, 138, 472, 20));
  bar.setIndeterminate(true);
  bar.setMinValue(0);
  bar.setMaxValue(1);
  view.addSubview(bar);
  const detail = label(114, 18, 12, false);
  detail.setTextColor($.NSColor.secondaryLabelColor);
  const message = label(54, 54, 13, false);

  ObjC.registerSubclass({
    name: 'ShiftHappensWindowController',
    methods: {
      'tick:': {types: ['void', ['id']], implementation: function () { guarded(tick); }},
      'cancel:': {types: ['void', ['id']], implementation: function () { guarded(cancel); }},
      'copyDetails:': {types: ['void', ['id']], implementation: function () { guarded(copyDetails); }},
      'tryAgain:': {types: ['void', ['id']], implementation: function () { guarded(start); }},
      'close:': {types: ['void', ['id']], implementation: function () { app.terminate(null); }},
    },
  });
  const controller = $.ShiftHappensWindowController.alloc.init;
  function button(title, x, action, key) {
    const made = $.NSButton.buttonWithTitleTargetAction(title, controller, action);
    made.setFrame($.NSMakeRect(x, 14, 120, 32));
    if (key) made.setKeyEquivalent(key);
    made.setHidden(true);
    view.addSubview(made);
    return made;
  }
  const cancelButton = button('Cancel', 376, 'cancel:', '\u001b');
  const closeButton = button('Close', 376, 'close:', '\r');
  const againButton = button('Try again', 250, 'tryAgain:', '');
  const copyButton = button('Copy details', 24, 'copyDetails:', '');
  const files = $.NSFileManager.defaultManager;

  let task = null, state = 'running', logFile = '', failure = '', samples = [], stepKey = '', cancelledAt = 0,
    endAt = 0;

  function guarded(work) {
    try { work(); } catch (error) { headline.setStringValue('Something went wrong in this window: ' + error); }
  }
  function show(buttons) {
    [cancelButton, closeButton, againButton, copyButton].forEach(function (each) {
      each.setHidden(buttons.indexOf(each) < 0);
    });
  }
  function read(path) {
    const text = $.NSString.stringWithContentsOfFileEncodingError(path, 4, null);   // UTF-8
    return text.isNil() ? '' : text.js;
  }
  function size(bytes) {
    return bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + ' GB' : Math.round(bytes / 1e6) + ' MB';
  }
  function left(seconds) {
    if (seconds < 60) return 'less than a minute left';
    if (seconds < 90 * 60) return 'about ' + Math.ceil(seconds / 60) + ' min left';
    return 'about ' + (seconds / 3600).toFixed(1) + ' h left';
  }

  function start() {
    files.createFileAtPathContentsAttributes(progressFile, $.NSData.data, $.NSDictionary.dictionary);   // empty
    files.removeItemAtPathError(progressFile + '.cancel', null);
    state = 'running'; samples = []; stepKey = ''; cancelledAt = 0; failure = '';
    headline.setStringValue(installing ? 'Getting ready to install Shift Happens' : 'Removing Shift Happens');
    detail.setStringValue('');
    message.setStringValue('');
    bar.setIndeterminate(true);
    bar.startAnimation(null);
    show(installing ? [cancelButton] : []);
    task = $.NSTask.alloc.init;
    task.setLaunchPath('/bin/bash');
    task.setArguments($(installing ? [script, '--progress', progressFile]
                                   : [script, '--uninstall', '--progress', progressFile]));
    task.setStandardInput($.NSFileHandle.fileHandleWithNullDevice);
    task.setStandardOutput($.NSFileHandle.fileHandleWithNullDevice);
    // what install.sh says on stderr is kept beside the progress file: a script that stops before its first step
    // leaves no other trace (a macOS 26.6 Mac, 2026-12-01: an empty progress file and no install.log)
    files.createFileAtPathContentsAttributes(progressFile + '.stderr', $.NSData.data, $.NSDictionary.dictionary);
    task.setStandardError($.NSFileHandle.fileHandleForWritingAtPath(progressFile + '.stderr'));
    task.launch;
  }

  // The same install in Terminal, as the app's launcher does when this window cannot open: for a script that ended
  // before it reported a single step from here.
  function inTerminal() {
    const open = $.NSTask.alloc.init;
    open.setLaunchPath('/usr/bin/open');
    open.setArguments($(['-a', 'Terminal', script]));
    open.launch;
    app.terminate(null);
  }

  function cancel() {
    if (state !== 'running' || !task) return;
    state = 'stopping';
    cancelledAt = Date.now();
    headline.setStringValue('Stopping…');
    detail.setStringValue('');
    message.setStringValue('');
    show([]);
    files.createFileAtPathContentsAttributes(progressFile + '.cancel', $.NSData.data, $.NSDictionary.dictionary);
  }

  function copyDetails() {
    const lines = logFile ? read(logFile).split('\n') : [];
    const text = failure + '\n\nmacOS ' + $.NSProcessInfo.processInfo.operatingSystemVersionString.js + '\n\n' +
      lines.slice(Math.max(0, lines.length - 200)).join('\n');
    const board = $.NSPasteboard.generalPasteboard;
    board.clearContents;
    board.setStringForType(text, 'public.utf8-plain-text');
    copyButton.setTitle('Copied');
  }

  function tick() {
    if (state === 'finished') {
      if (endAt && Date.now() > endAt) app.terminate(null);
      return;
    }
    if (state === 'failed') return;
    let step = null, done = 0, note = '', end = null;
    read(progressFile).split('\n').forEach(function (line) {
      let item;
      try { item = JSON.parse(line); } catch (error) { return; }   // a line still being written
      if (item.event === 'step') { step = item; step.key = line; done = 0; note = ''; }
      else if (item.event === 'progress') done = item.done || 0;
      else if (item.event === 'note') note = item.message;
      else if (['done', 'error', 'cancelled'].indexOf(item.event) >= 0) end = item;
    });
    const running = task !== null && task.isRunning;

    if (end === null && running) {
      if (state === 'stopping') {
        const waited = Date.now() - cancelledAt;
        if (waited > 15000) task.terminate;
        if (waited > 25000) app.terminate(null);
        return;
      }
      if (step) {
        if (stepKey !== step.key) { stepKey = step.key; samples = []; }
        headline.setStringValue(installing ? 'Step ' + step.index + ' of ' + step.count + ': ' + step.title : step.title);
        const now = Date.now() / 1000;
        samples.push([now, done]);
        while (samples.length > 2 && now - samples[0][0] > 15) samples.shift();   // the speed over the last 15 s
        const first = samples[0], rate = now > first[0] + 2 ? (done - first[1]) / (now - first[0]) : 0;
        if (step.total > 0) {
          bar.setIndeterminate(false);
          bar.setDoubleValue(Math.min(done / step.total, 0.99));
          let words = size(Math.min(done, step.total)) + ' of about ' + size(step.total);
          if (rate > 1000) {
            words += '  ·  ' + (rate / 1e6).toFixed(1) + ' MB/s  ·  ' +
              (done < step.total ? left((step.total - done) / rate) : 'almost done');
          }
          detail.setStringValue(words);
        } else {
          bar.setIndeterminate(true);
          bar.startAnimation(null);
          detail.setStringValue('');
        }
      }
      message.setStringValue(note || (installing ?
        'This takes 10 to 60 minutes, depending on the connection. You can use the Mac meanwhile; it stays awake ' +
        'until this is done.' : ''));
      return;
    }
    if (end === null && step === null && installing && state !== 'stopping') {   // it ended before its first step
      inTerminal();
      return;
    }
    if (end === null) {
      end = state === 'stopping' ? {event: 'cancelled'}
        : {event: 'error', message: 'The installer stopped unexpectedly (exit status ' + task.terminationStatus + ').'};
    }
    bar.stopAnimation(null);
    bar.setIndeterminate(false);
    detail.setStringValue('');
    state = 'finished';
    if (end.event === 'cancelled') {
      app.terminate(null);
    } else if (end.event === 'done' && installing) {
      bar.setDoubleValue(1);
      headline.setStringValue('Shift Happens is installed');
      message.setStringValue('Opening it now. Next time, open it from Applications in your home folder, or press ' +
        'Command-Space and type Shift Happens.');
      $.NSWorkspace.sharedWorkspace.openURL($.NSURL.fileURLWithPath(
        $.NSHomeDirectory().js + '/Applications/Shift Happens.app'));
      endAt = Date.now() + 4000;
      show([]);
    } else if (end.event === 'done') {
      const sentences = (end.message || 'Shift Happens was removed.').split('. ');
      bar.setDoubleValue(1);
      headline.setStringValue(sentences[0].replace(/\.$/, '') + '.');
      message.setStringValue(sentences.slice(1).join('. '));
      show([closeButton]);
    } else {
      bar.setDoubleValue(0);
      failure = end.message || 'The installer stopped unexpectedly.';
      logFile = end.log || '';
      headline.setStringValue(installing ? 'Shift Happens could not be installed' : 'Shift Happens could not be removed');
      message.setStringValue(failure);
      copyButton.setTitle('Copy details');
      show(logFile ? [closeButton, againButton, copyButton] : [closeButton, againButton]);
      state = 'failed';
    }
  }

  $.NSTimer.scheduledTimerWithTimeIntervalTargetSelectorUserInfoRepeats(0.5, controller, 'tick:', null, true);
  start();
  window.center;
  window.makeKeyAndOrderFront(null);
  app.activateIgnoringOtherApps(true);
  app.run;
}
