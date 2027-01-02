import QtQuick
import QtQuick.Effects
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui

BarWidget {
  id: root
  moduleName: "ninmu.jaikooo"
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  // One entry per port. The first unit that is running, else enabled, is the one Start/Stop controls.
  property var servers: [
    { port: 11434, units: ["user/jaikooo.service", "system/jaikooo-serve.service"] },
    { port: 11435, units: ["system/jaikooo-braid.service"] },
    { port: 11437, units: ["user/jaikooo-nano.service"] },
    { port: 11438, units: [] }
  ]
  property bool popupOpen: false
  property bool liveBarEnabled: setting("live", true) !== false
  property bool controlFailed: false
  property bool hasChat: false
  property bool hasModels: false
  property bool hasStartup: false
  // Known only once systemd has answered. Until then the switch stays hidden.
  property bool startupKnown: false
  property bool startupEnabled: false
  property string startupModel: ""

  property real ramTotal: 0
  property real ramFree: 0
  readonly property bool ramLow: ramTotal > 0 && ramFree < Math.min(6, ramTotal * 0.05)

  property var rows: []
  // Aggregates over the server rows, recomputed after each reply.
  property bool online: false
  property bool busy: false
  property real speed: 0

  function close() { popupOpen = false }
  function launch(command) {
    close()
    if (bar) bar.run(command)
  }
  function metric(n) {
    return typeof n === "number" && isFinite(n) && n > 0 && n < 1000000 ? n : 0
  }
  function number(n, decimals) { return Commons.I18n.formatNumber(n, decimals || 0) }
  function summarize() {
    let on = false, active = false, tps = 0
    for (const s of rows) {
      if (s.online) on = true
      if (s.online && s.busy) { active = true; tps = Math.max(tps, s.tps) }
    }
    online = on
    busy = active
    speed = tps
  }
  function refresh() {
    meminfo.reload()
    for (const s of rows) s.poll()
    if (popupOpen) refreshUnits()
  }
  function refreshUnits() {
    for (const s of rows) s.pollUnits()
    if (hasStartup && !startup.running && !startupOff.running) startup.running = true
  }

  FileView {
    id: meminfo
    path: "/proc/meminfo"
    onLoaded: {
      const t = text()
      const total = t.match(/^MemTotal:\s+(\d+)/m), free = t.match(/^MemAvailable:\s+(\d+)/m)
      if (!total || !free) return
      root.ramTotal = Number(total[1]) / 1048576
      root.ramFree = Number(free[1]) / 1048576
    }
  }

  // Limit the transfer itself. Never follow redirects or pass the reply to a shell.
  component Probe: Process {
    id: probe
    required property int port
    required property string path
    // curlCode is curl's exit code: 28 is a timeout, 7 a refused connection.
    signal received(var payload, int curlCode)
    command: ["curl", "-q", "--noproxy", "*", "--fail", "--silent", "--max-time", "2",
              "--max-filesize", "16384", "--write-out", "\n%{exitcode}", "http://127.0.0.1:" + port + path]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        const at = text.lastIndexOf("\n")
        let payload = null
        try { payload = JSON.parse(text.slice(0, at)) } catch (e) {}
        probe.received(payload, parseInt(text.slice(at + 1)) || 0)
      }
    }
  }

  component UnitProbe: Process {
    id: unitProbe
    required property string scope
    required property var names
    signal received(var found)
    command: ["systemctl", "--" + scope, "show", "--property=Id,LoadState,ActiveState,UnitFileState"].concat(names)
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        const found = []
        for (const block of text.slice(0, 16384).split("\n\n")) {
          const u = { scope: unitProbe.scope }
          for (const line of block.trim().split("\n")) {
            const at = line.indexOf("=")
            if (at > 0) u[line.slice(0, at)] = line.slice(at + 1)
          }
          if (u.LoadState === "loaded" && unitProbe.names.indexOf(u.Id) >= 0) found.push(u)
        }
        unitProbe.received(found)
      }
    }
  }

  component Server: QtObject {
    id: server
    required property var modelData
    readonly property int port: modelData.port
    property bool online: false
    property bool busy: false
    property bool braid: false
    property bool nano: false
    property bool glimmer: false
    property string name: ""
    property real tps: 0
    property real memory: 0
    property real resident: 0
    property int misses: 0
    property real lastTokens: -1

    property var userUnits: []
    property var systemUnits: []
    readonly property var unit: {
      const all = userUnits.concat(systemUnits)
      return all.find(u => u.ActiveState === "active" || u.ActiveState === "activating")
        || all.find(u => u.UnitFileState === "enabled") || all[0] || null
    }
    readonly property bool running: unit !== null
      && (unit.ActiveState === "active" || unit.ActiveState === "activating")
    // Loaded by systemd but not answering yet: these models take up to a minute to load.
    readonly property string phase: online ? (busy ? "busy" : "idle") : running ? "loading"
      : unit && unit.ActiveState === "failed" ? "failed" : "stopped"

    function names(scope) {
      return modelData.units.filter(u => u.startsWith(scope + "/")).map(u => u.slice(scope.length + 1))
    }
    function poll() { if (!health.running && !telemetry.running) health.running = true }
    function pollUnits() {
      if (userProbe.names.length && !userProbe.running) userProbe.running = true
      if (systemProbe.names.length && !systemProbe.running) systemProbe.running = true
    }
    function control() {
      if (!unit || controller.running) return
      root.controlFailed = false
      // System units ask for authorization through the desktop's polkit prompt.
      controller.command = ["systemctl", "--" + unit.scope, running ? "stop" : "start", unit.Id]
      controller.running = true
    }
    // A server deep in a long prompt can miss a reply or two, so one timeout does not mean it stopped.
    function missed(curlCode) {
      // Nano and Glimmer only answer between requests, so a timeout (not a refused connection) means generating.
      if ((nano || glimmer) && online && curlCode === 28) { busy = true; root.summarize(); return }
      misses++
      if (misses >= 3 || !online) { online = false; busy = false; lastTokens = -1 }
      root.summarize()
    }
    function update(d, curlCode) {
      if (!d || typeof d.model !== "string" || !d.model.trim() || d.model.length > 256) { missed(curlCode); return }
      misses = 0
      name = d.model.replace(/[\x00-\x1f\x7f]/g, " ").replace(/-\d{5}-of-\d{5}\.gguf$/, "").slice(0, 96)
      tps = root.metric(d.decode_tps)
      memory = root.metric(braid ? d.memory_gib : d.vram_gib)
      resident = root.metric(d.resident_pct)
      if (braid) busy = root.metric(d.active_slots) > 0
      else if (nano || glimmer) busy = false
      else {
        const tokens = root.metric(d.generated_tokens) + root.metric(d.context_pos)
        busy = lastTokens >= 0 && tokens !== lastTokens && tokens > 0
        lastTokens = tokens
      }
      online = true
      root.summarize()
    }

    readonly property Probe health: Probe {
      port: server.port
      path: "/health"
      onReceived: (d, curlCode) => {
        if (!d || d.status !== "ok") { server.missed(curlCode); return }
        server.braid = d.engine === "jaikooo-braid"
        server.nano = d.engine === "jaikooo-nano"
        server.glimmer = d.engine === "jaikooo-glimmer"
        if (server.braid || server.nano || server.glimmer) server.update(d, curlCode)
        else telemetry.running = true
      }
    }
    readonly property Probe telemetry: Probe {
      port: server.port
      path: "/api/telemetry"
      onReceived: (d, curlCode) => server.update(d, curlCode)
    }
    readonly property UnitProbe userProbe: UnitProbe {
      scope: "user"
      names: server.names("user")
      onReceived: found => server.userUnits = found
    }
    readonly property UnitProbe systemProbe: UnitProbe {
      scope: "system"
      names: server.names("system")
      onReceived: found => server.systemUnits = found
    }
    readonly property Process controller: Process {
      onExited: code => {
        root.controlFailed = code !== 0
        server.misses = 3
        root.refresh()
      }
    }
  }

  Instantiator {
    model: root.servers
    delegate: Server {}
    onObjectAdded: (index, object) => {
      const next = root.rows.slice()
      next.splice(index, 0, object)
      root.rows = next
      object.poll()
      if (root.popupOpen) object.pollUnits()
    }
    onObjectRemoved: (index, object) => root.rows = root.rows.filter(s => s !== object)
  }

  // Only offer the desktop tools that are installed.
  Process {
    id: tools
    command: ["sh", "-c", "command -v jaikooo-chat; command -v jaikooo-models; command -v jaikooo-startup"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        root.hasChat = /\/jaikooo-chat$/m.test(text)
        root.hasModels = /\/jaikooo-models$/m.test(text)
        root.hasStartup = /\/jaikooo-startup$/m.test(text)
        if (root.popupOpen) root.refreshUnits()
      }
    }
  }
  Process {
    id: startup
    property bool again: false
    command: ["jaikooo-startup", "status", "--json"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        try {
          const d = JSON.parse(text)
          root.startupEnabled = d.enabled === true
          root.startupModel = String(d.model || "").replace(/[\x00-\x1f\x7f]/g, " ").slice(0, 96)
          root.startupKnown = true
        } catch (e) { root.startupKnown = false }
      }
    }
    onExited: {
      if (!again) return
      again = false
      running = true
    }
  }
  Process {
    id: startupOff
    command: ["jaikooo-startup", "off"]
    onExited: code => {
      root.controlFailed = code !== 0
      // A check that began before the change shows the old state, so ask again after it.
      if (startup.running) startup.again = true
      else startup.running = true
    }
  }

  Timer {
    interval: root.popupOpen ? 2000 : 5000
    running: root.popupOpen || (root.liveBarEnabled && !root.underFullscreen)
    repeat: true
    triggeredOnStart: true
    onTriggered: root.refresh()
  }
  onPopupOpenChanged: {
    if (!popupOpen) return
    controlFailed = false
    if (!tools.running) tools.running = true
    refresh()
  }

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    active: root.liveBarEnabled && root.ramLow
    dimmed: root.liveBarEnabled && !root.online && !root.ramLow
    text: {
      if (!root.liveBarEnabled || root.vertical) return ""
      if (root.ramLow) return strings.t("bar.low").arg(root.number(root.ramFree))
      if (root.busy && root.speed > 0) return strings.t("bar.speed").arg(root.number(root.speed))
      return ""
    }
    // The owl is an image, so the button's own label is replaced by the row below.
    labelVisible: false
    hasVisualContent: true
    fixedWidth: root.vertical ? -1 : text === "" ? Style.bar.iconSlot : face.implicitWidth + scaledHorizontalMargin * 2
    fixedHeight: root.vertical ? Style.bar.iconSlot : -1

    Row {
      id: face
      readonly property color tint: button.active ? button.activeColor : button.foreground
      anchors.centerIn: parent
      spacing: Style.space(5)
      scale: button.pressScale

      Item {
        width: Style.bar.iconSize
        height: width
        anchors.verticalCenter: parent.verticalCenter
        Image {
          id: owl
          anchors.fill: parent
          source: Qt.resolvedUrl("icon.png")
          sourceSize: Qt.size(Math.round(width * Screen.devicePixelRatio), Math.round(height * Screen.devicePixelRatio))
          visible: false
          layer.enabled: true
        }
        // Paint the theme color through the icon's alpha.
        Rectangle {
          anchors.fill: parent
          color: face.tint
          layer.enabled: true
          layer.effect: MultiEffect {
            maskEnabled: true
            maskSource: owl
            maskThresholdMin: 0.5
            maskSpreadAtMin: 1.0
          }
        }
      }
      Text {
        anchors.verticalCenter: parent.verticalCenter
        visible: button.text !== ""
        textFormat: Text.PlainText
        text: button.text
        color: face.tint
        font.family: button.fontFamily
        font.pixelSize: button.fontSize
        renderType: Text.NativeRendering
      }
    }
    tooltipText: strings.t(root.ramLow ? "tooltip.low" : root.busy ? "tooltip.busy"
                           : root.online ? "tooltip.idle" : "tooltip.offline")
                 .replace("%1", root.number(root.ramFree))
    onPressed: mouseButton => {
      if (mouseButton === Qt.RightButton && root.hasChat) root.launch("jaikooo-chat")
      else root.popupOpen = !root.popupOpen
    }
  }

  component Label: Text {
    textFormat: Text.PlainText
    color: Commons.Color.popups.text
    font.family: Style.font.family
    font.pixelSize: Style.font.body
    elide: Text.ElideRight
  }
  // A caption on one side and its value on the other.
  component Stat: Item {
    property string label: ""
    property string value: ""
    width: parent ? parent.width : 0
    implicitHeight: valueText.implicitHeight
    Label { anchors.left: parent.left; text: parent.label; opacity: 0.65 }
    Label { id: valueText; anchors.right: parent.right; text: parent.value }
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(360))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      width: parent.width
      spacing: Style.space(12)

      Column {
        width: parent.width
        spacing: Style.space(6)
        Stat {
          label: strings.t("ram")
          value: strings.t("ram.free").arg(root.number(root.ramFree)).arg(root.number(root.ramTotal))
        }
        Rectangle {
          width: parent.width
          height: Style.space(6)
          radius: Style.cornerRadius > 0 ? height / 2 : 0
          color: Util.alpha(Commons.Color.popups.text, 0.14)
          Rectangle {
            anchors.left: parent.left
            height: parent.height
            radius: parent.radius
            width: root.ramTotal > 0 ? parent.width * (1 - root.ramFree / root.ramTotal) : 0
            color: root.ramLow ? Commons.Color.urgent : Commons.Color.accent
          }
        }
        Label {
          visible: root.ramLow
          width: parent.width
          wrapMode: Text.Wrap
          color: Commons.Color.urgent
          text: strings.t("ram.low")
        }
      }

      Repeater {
        model: root.rows
        Column {
          id: row
          required property var modelData
          readonly property var server: modelData
          visible: server !== null && (server.online || server.unit !== null)
          width: column.width
          spacing: Style.space(6)

          PanelSeparator { foreground: Commons.Color.popups.text }
          Item {
            width: parent.width
            implicitHeight: Math.max(heading.implicitHeight, toggle.implicitHeight)
            Column {
              id: heading
              anchors.left: parent.left
              anchors.right: toggle.left
              anchors.rightMargin: Style.space(8)
              anchors.verticalCenter: parent.verticalCenter
              Label {
                width: parent.width
                font.bold: true
                text: !row.server ? "" : row.server.online ? row.server.name : row.server.unit
                      ? row.server.unit.Id.replace(".service", "") : ""
              }
              Label {
                width: parent.width
                font.pixelSize: Style.font.caption
                opacity: 0.65
                text: {
                  switch (row.server ? row.server.phase : "") {
                    case "busy": return strings.t("state.busy")
                    case "idle": return strings.t("state.idle")
                    case "loading": return strings.t("state.loading")
                    case "failed": return strings.t("state.failed")
                    default: return strings.t("state.stopped")
                  }
                }
              }
            }
            Button {
              id: toggle
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              visible: row.server !== null && row.server.unit !== null
              enabled: row.server !== null && !row.server.controller.running
              bordered: true
              text: row.server && row.server.running ? strings.t("stop") : strings.t("start")
              onClicked: row.server.control()
            }
          }
          Stat {
            visible: row.server !== null && row.server.online
            label: strings.t("speed")
            value: row.server && row.server.tps > 0
                   ? strings.t("speed.value").arg(root.number(row.server.tps, 1)) : strings.t("speed.none")
          }
          Stat {
            visible: row.server !== null && row.server.online && row.server.memory > 0
            label: strings.t("memory")
            value: strings.t("memory.value").arg(root.number(row.server ? row.server.memory : 0, 1))
          }
          Stat {
            visible: row.server !== null && row.server.online && row.server.braid && row.server.resident > 0
            label: strings.t("resident")
            value: strings.t("resident.value").arg(root.number(row.server ? row.server.resident : 0))
          }
        }
      }

      Label {
        visible: !root.rows.some(s => s.online || s.unit !== null)
        text: strings.t("none")
      }
      Label {
        visible: root.controlFailed
        width: parent.width
        wrapMode: Text.Wrap
        color: Commons.Color.urgent
        text: strings.t("controlError")
      }

      PanelSeparator { foreground: Commons.Color.popups.text }
      Flow {
        width: parent.width
        spacing: Style.space(4)
        Button {
          visible: root.hasChat
          bordered: true
          text: strings.t("chat")
          onClicked: root.launch("jaikooo-chat")
        }
        Button {
          readonly property var core: root.rows.length > 0 ? root.rows[0] : null
          visible: core !== null && core.online && !core.braid && !core.glimmer
          bordered: true
          text: strings.t("web")
          onClicked: root.launch("omarchy-launch-browser http://127.0.0.1:" + core.port + "/")
        }
        Button {
          // The model picker restarts the user service, so hide it when a system unit owns the port.
          readonly property var core: root.rows.length > 0 ? root.rows[0] : null
          visible: root.hasModels && core !== null && (core.unit === null || core.unit.scope === "user")
          bordered: true
          text: strings.t("models")
          onClicked: root.launch("omarchy-launch-tui jaikooo-models list")
        }
        Button {
          visible: root.online
          bordered: true
          text: strings.t("copy")
          onClicked: {
            const s = root.rows.find(s => s.online)
            if (s) root.launch("printf %s http://127.0.0.1:" + s.port + "/v1 | wl-copy")
          }
        }
      }
      Toggle {
        visible: root.hasStartup && root.startupKnown
        width: parent.width
        label: strings.t("startup")
        description: root.startupEnabled ? strings.t("startup.on").arg(root.startupModel) : strings.t("startup.off")
        checked: root.startupEnabled
        foreground: Commons.Color.popups.text
        titleSize: Style.font.body
        // Turning it on means choosing a model, so that opens the picker.
        onClicked: {
          if (!root.startupEnabled) root.launch("omarchy-launch-tui jaikooo-startup choose")
          else if (!startupOff.running) startupOff.running = true
        }
      }
      Toggle {
        width: parent.width
        label: strings.t("live")
        description: strings.t("live.detail")
        checked: root.liveBarEnabled
        foreground: Commons.Color.popups.text
        titleSize: Style.font.body
        onClicked: if (root.bar) root.bar.run("omarchy bar set ninmu.jaikooo live "
                                               + (root.liveBarEnabled ? "false" : "true") + " --json")
      }
    }
  }
}
