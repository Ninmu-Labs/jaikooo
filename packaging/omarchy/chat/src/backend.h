#pragma once

#include <QElapsedTimer>
#include <QJsonArray>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QVariantList>

class Backend : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString model MEMBER model NOTIFY changed)
    Q_PROPERTY(QString error MEMBER error NOTIFY changed)
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(bool checking MEMBER checking NOTIFY changed)
    Q_PROPERTY(QString answer MEMBER answer NOTIFY changed)
    Q_PROPERTY(double ttft MEMBER ttft NOTIFY changed)
    Q_PROPERTY(double rate MEMBER rate NOTIFY changed)
    Q_PROPERTY(QVariantList results MEMBER results NOTIFY changed)

public:
    explicit Backend(quint16 port = 11434);
    bool busy() const { return reply != nullptr; }
    Q_INVOKABLE void refresh(bool sanity = false);
    Q_INVOKABLE void send(const QString &text);
    Q_INVOKABLE void clear();
    Q_INVOKABLE void cancel();

signals:
    void changed();
    void completed();
    void checkResult(const QVariantMap &result);
    void checksFinished(bool passed);

private:
    enum Step { Health, Models, Chat, Arithmetic, Code, Json };
    void request(Step step);
    void consume();
    void finish();
    void report(bool passed);

    QNetworkAccessManager network;
    QNetworkReply *reply = nullptr;
    const QString base;
    Step step = Health;
    QElapsedTimer clock;
    QByteArray buffer;
    int bytes = 0, pieces = 0;
    bool checking = false, passed = true, done = false;
    QString model, answer, error, prompt;
    double ttft = -1, rate = 0;
    QJsonArray history;
    QVariantList results;
};
