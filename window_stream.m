// Single-window ScreenCaptureKit bridge. Only the latest complete frame is retained.
// Native callbacks never enter Python or write to disk.
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <Accelerate/Accelerate.h>
#import <mach/mach_time.h>

@interface SheepWindowFeed : NSObject <SCStreamOutput, SCStreamDelegate>
@property(nonatomic,strong) SCStream *stream;
@property(nonatomic,strong) NSCondition *gate;
@property(nonatomic,strong) id surface;
@property(nonatomic) uint64_t stamp, barrier;
@property(nonatomic) BOOL closed;
@property(nonatomic) int width, height;
@property(nonatomic) double msPerTick;
@end

@implementation SheepWindowFeed
- (void)stream:(SCStream *)sender didStopWithError:(NSError *)error {
    [self invalidate];
}

- (void)invalidate {
    [_gate lock];
    _closed = YES;
    _surface = nil;
    [_gate broadcast];
    [_gate unlock];
}

- (void)stream:(SCStream *)sender didOutputSampleBuffer:(CMSampleBufferRef)sample
        ofType:(SCStreamOutputType)type {
    @autoreleasepool {
        if (type != SCStreamOutputTypeScreen || !CMSampleBufferIsValid(sample)) return;
        NSArray *list = (__bridge NSArray *)CMSampleBufferGetSampleAttachmentsArray(sample, false);
        NSDictionary *info = list.firstObject;
        NSNumber *status = info[SCStreamFrameInfoStatus];
        if (!status || status.integerValue != SCFrameStatusComplete) {
            if (status && (status.integerValue == SCFrameStatusBlank ||
                           status.integerValue == SCFrameStatusSuspended ||
                           status.integerValue == SCFrameStatusStopped)) {
                [self invalidate];
            }
            return;
        }
        uint64_t time = [info[SCStreamFrameInfoDisplayTime] unsignedLongLongValue];
        CVPixelBufferRef buf = CMSampleBufferGetImageBuffer(sample);
        if (!time || !buf || CVPixelBufferGetWidth(buf) != _width ||
            CVPixelBufferGetHeight(buf) != _height ||
            CVPixelBufferGetPixelFormatType(buf) != kCVPixelFormatType_32BGRA) return;
        [_gate lock];
        if (!_closed && time > _stamp && time > _barrier) {
            _stamp = time;
            _surface = (__bridge id)buf;
            [_gate signal];
        }
        [_gate unlock];
    }
}
@end

static void finish(SheepWindowFeed *f) {
    [f invalidate];
    SCStream *stream = f.stream;
    f.stream = nil;
    if (!stream) return;
    [stream removeStreamOutput:f type:SCStreamOutputTypeScreen error:nil];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [stream stopCaptureWithCompletionHandler:^(NSError *e) { dispatch_semaphore_signal(done); }];
    dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 500*NSEC_PER_MSEC));
}

void *sheep_open(uint32_t wid, int pid, int width, int height) {
    @autoreleasepool {
        if (!wid || pid<=0 || width<=0 || height<=0 || !CGPreflightScreenCaptureAccess()) return NULL;
        dispatch_semaphore_t found = dispatch_semaphore_create(0);
        __block SCWindow *window = nil;
        [SCShareableContent getShareableContentExcludingDesktopWindows:YES onScreenWindowsOnly:YES
            completionHandler:^(SCShareableContent *content, NSError *err) {
                for (SCWindow *w in content.windows) {
                    if (w.windowID == wid && w.owningApplication.processID == pid && w.isOnScreen) {
                        window = w;
                        break;
                    }
                }
                dispatch_semaphore_signal(found);
            }];
        if (dispatch_semaphore_wait(found,dispatch_time(DISPATCH_TIME_NOW,1500*NSEC_PER_MSEC)) || !window)
            return NULL;
        SCContentFilter *filter = [[SCContentFilter alloc] initWithDesktopIndependentWindow:window];
        SCStreamConfiguration *conf = [SCStreamConfiguration new];
        conf.width = width;
        conf.height = height;
        conf.minimumFrameInterval = CMTimeMake(1,60);
        conf.queueDepth = 3;
        conf.pixelFormat = kCVPixelFormatType_32BGRA;
        conf.colorSpaceName = kCGColorSpaceSRGB;
        conf.showsCursor = NO;
        conf.capturesAudio = NO;
        conf.ignoreShadowsSingleWindow = YES;
        conf.includeChildWindows = NO;
        conf.scalesToFit = YES;
        conf.preservesAspectRatio = YES;
        conf.captureResolution = SCCaptureResolutionBest;
        SheepWindowFeed *f = [SheepWindowFeed new];
        f.width = width;
        f.height = height;
        f.gate = [NSCondition new];
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        f.msPerTick = (double)tb.numer / tb.denom / 1e6;
        f.stream = [[SCStream alloc] initWithFilter:filter configuration:conf delegate:f];
        dispatch_queue_t q = dispatch_queue_create("sheep.window.feed", DISPATCH_QUEUE_SERIAL);
        if (![f.stream addStreamOutput:f type:SCStreamOutputTypeScreen sampleHandlerQueue:q error:nil]) {
            f.stream = nil;
            return NULL;
        }
        dispatch_semaphore_t started = dispatch_semaphore_create(0);
        __block BOOL ok = NO;
        [f.stream startCaptureWithCompletionHandler:^(NSError *err) {
            ok = !err;
            dispatch_semaphore_signal(started);
        }];
        if (dispatch_semaphore_wait(started,dispatch_time(DISPATCH_TIME_NOW,1500*NSEC_PER_MSEC)) || !ok) {
            finish(f);
            return NULL;
        }
        return (__bridge_retained void *)f;
    }
}

void sheep_discard(void *handle) {
    SheepWindowFeed *f = (__bridge SheepWindowFeed *)handle;
    [f.gate lock];
    f.barrier = mach_absolute_time();
    f.surface = nil;
    [f.gate unlock];
}

// Consumer operations are serialized by the caller. A successful read consumes
// the buffer and makes an independent RGB copy with the actual IOSurface stride.
int sheep_read(void *handle, uint8_t *out, size_t capacity, int waitMs, int maxAgeMs, double *age, uint64_t *token) {
    @autoreleasepool {
        SheepWindowFeed *f = (__bridge SheepWindowFeed *)handle;
        if (capacity != (size_t)f.width*f.height*3 || !out) return -1;
        NSDate *until = [NSDate dateWithTimeIntervalSinceNow:waitMs/1000.];
        [f.gate lock];
        __attribute__((objc_precise_lifetime)) id image = nil;
        uint64_t stamp = 0;
        while (!f.closed) {
            stamp = f.stamp;
            uint64_t now = mach_absolute_time();
            image = f.surface;
            f.surface = nil;
            if (image && stamp>f.barrier && now>=stamp && (now-stamp)*f.msPerTick<=maxAgeMs) break;
            image = nil;
            if (!waitMs || ![f.gate waitUntilDate:until]) break;
        }
        BOOL closed = f.closed;
        [f.gate unlock];
        if (closed) return -1;
        if (!image) return 0;
        CVPixelBufferRef b = (__bridge CVPixelBufferRef)image;
        if (CVPixelBufferLockBaseAddress(b,kCVPixelBufferLock_ReadOnly)!=kCVReturnSuccess) return 0;
        vImage_Buffer src = {CVPixelBufferGetBaseAddress(b),f.height,f.width,CVPixelBufferGetBytesPerRow(b)};
        vImage_Buffer dst = {out,f.height,f.width,(size_t)f.width*3};
        vImage_Error result = vImageConvert_BGRA8888toRGB888(&src,&dst,kvImageNoFlags);
        CVPixelBufferUnlockBaseAddress(b,kCVPixelBufferLock_ReadOnly);
        *token = stamp;
        *age = (mach_absolute_time()-stamp)*f.msPerTick;
        if (result != kvImageNoError) return -1;
        return *age<=maxAgeMs ? 1 : 0;
    }
}

// Check a speculative result under the same lock as delivery and click barriers.
int sheep_current(void *handle, uint64_t token, int limitMs, int latest) {
    SheepWindowFeed *f = (__bridge SheepWindowFeed *)handle;
    [f.gate lock];
    uint64_t now = mach_absolute_time();
    BOOL valid = !f.closed && token > f.barrier && token <= now &&
                 (!latest || token == f.stamp) && (now-token)*f.msPerTick <= limitMs;
    [f.gate unlock];
    return valid;
}

void sheep_close(void *handle) {
    @autoreleasepool {
        SheepWindowFeed *f = (__bridge_transfer SheepWindowFeed *)handle;
        finish(f);
    }
}
