import type {TurboModule} from 'react-native';
import {TurboModuleRegistry} from 'react-native';

export interface Spec extends TurboModule {
  ping(): Promise<string>;
  readRgb8(uri: string): Promise<Array<number>>;
  readRgb224(uri: string): Promise<Array<number>>;
}

export default TurboModuleRegistry.getEnforcing<Spec>(
  'NativePhotoProcessor',
);